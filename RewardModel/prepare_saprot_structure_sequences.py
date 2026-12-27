#!/usr/bin/env python3
"""Build the SaProt structure-aware sequence table for a dataset's targets.

For every distinct ``protein_accession`` in the given split parquets this
script fetches the AlphaFold DB prediction, converts it to a SaProt
structure-aware sequence with foldseek, masks low-confidence residues, and
writes one JSONL record per target.

Structures are deleted as soon as their 3Di string has been extracted, so the
peak disk cost is one structure per worker rather than the ~4 GB the full set
would occupy. The JSONL output is append-only and resumable: re-running skips
accessions already present.

Targets with no usable AlphaFold model fall back to SaProt's documented
sequence-only form ``M#K#T#...``, which keeps the amino acids and leaves the
structure channel empty, so the row set stays identical to the ESM2 arm.

Example
-------
    python RewardModel/prepare_saprot_structure_sequences.py \
        --split-dir dataset/processed/chembl_37/scaffold_component_split_median \
        --split-dir dataset/processed/chembl_37/target_aware_random_assay_activity_balanced_median \
        --foldseek ~/.local/bin/foldseek \
        --output RewardModel/reward_model/data/saprot/chembl_37_structure_sequences.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from reward_model.data_processing.saprot_structure import (  # noqa: E402
    DEFAULT_PLDDT_THRESHOLD,
    StructureSequenceError,
    StructureSequenceRecord,
    masked_structure_aware_sequence,
    select_afdb_entry,
    structure_aware_sequence_from_pdb,
)

AFDB_PREDICTION_API = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"

# Statuses that mean "we learned something durable about this target". Anything
# else is a transient network problem, and a resumed run retries it rather than
# leaving the target permanently masked because EBI rate-limited us once.
TERMINAL_STATUSES = frozenset(
    {"structure", "no_alphafold_entry", "no_usable_model", "no_pdb_url"}
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--split-dir",
        action="append",
        required=True,
        help=(
            "Directory holding train/val/test.parquet. Repeat to cover several "
            "splits; their accessions are unioned into one table."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination JSONL file (append-only, resumable)",
    )
    parser.add_argument(
        "--foldseek",
        default=os.environ.get("FOLDSEEK_BIN", ""),
        help="Path to the foldseek binary (or set FOLDSEEK_BIN)",
    )
    parser.add_argument(
        "--plddt-threshold",
        type=float,
        default=DEFAULT_PLDDT_THRESHOLD,
        help=(
            "Residues whose AlphaFold pLDDT is below this get the '#' "
            "structure token. SaProt's documented setting is 70."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent download/foldseek workers",
    )
    parser.add_argument(
        "--scratch-dir",
        default=None,
        help=(
            "Where structures are written before being parsed and deleted. "
            "Defaults to the system temp directory."
        ),
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=60.0,
        help="Per-HTTP-request timeout in seconds",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="HTTP attempts per request before recording a transient failure",
    )
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=8,
        help=(
            "Extra attempts allowed when AlphaFold DB answers 429. These do "
            "not consume the --retries budget."
        ),
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.25,
        help=(
            "Seconds each worker pauses between a target's API call and its "
            "structure download. Keeps the request rate polite."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most this many accessions (0 = all). For smoke tests.",
    )
    return parser.parse_args()


def collect_accessions(split_dirs: List[str]) -> Dict[str, str]:
    """Union of ``accession -> ChEMBL protein sequence`` across the split dirs."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ImportError(
            "pyarrow is required; use the reward_model environment."
        ) from exc

    columns = ["protein_accession", "protein_sequence"]
    tables = []
    for split_dir in split_dirs:
        resolved = os.path.abspath(split_dir)
        for split_name in ("train", "val", "test"):
            path = os.path.join(resolved, f"{split_name}.parquet")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Split parquet not found: {path}")
            tables.append(pq.read_table(path, columns=columns))
    combined = pa.concat_tables(tables)

    mapping: Dict[str, str] = {}
    accessions = combined.column("protein_accession").to_pylist()
    sequences = combined.column("protein_sequence").to_pylist()
    for accession, sequence in zip(accessions, sequences):
        if not accession:
            raise ValueError(
                "A row has an empty protein_accession; SaProt preparation needs "
                "a UniProt accession for every target."
            )
        mapping.setdefault(str(accession), str(sequence))
    return mapping


def load_completed(output_path: str) -> Tuple[set, int]:
    """Return (accessions settled for good, number of transient rows dropped).

    Rows whose status is transient are rewritten out of the file so the retry
    produces exactly one record per accession.
    """
    if not os.path.exists(output_path):
        return set(), 0
    kept_lines: List[str] = []
    done = set()
    dropped = 0
    with open(output_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                accession = record["accession"]
                status = record.get("status", "")
            except (json.JSONDecodeError, KeyError):
                dropped += 1
                continue
            if status in TERMINAL_STATUSES and accession not in done:
                done.add(accession)
                kept_lines.append(line if line.endswith("\n") else line + "\n")
            else:
                dropped += 1
    if dropped:
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.writelines(kept_lines)
    return done, dropped


def _backoff_seconds(response, attempt: int) -> float:
    """How long to wait before retrying, honouring Retry-After when present."""
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(120.0, max(1.0, float(retry_after)))
            except ValueError:
                pass
    return min(60.0, 2.0 * (2 ** attempt))


def _request(
    session,
    url: str,
    *,
    timeout: float,
    retries: int,
    rate_limit_retries: int,
):
    """GET with exponential backoff; 429 gets its own, larger retry budget.

    AlphaFold DB rate-limits the files endpoint aggressively. Treating 429 as a
    normal failure would silently mask thousands of targets that do have
    structures, so it is retried separately and patiently.
    """
    last_status = None
    attempt = 0
    rate_limited = 0
    while attempt < retries:
        response = None
        try:
            response = session.get(url, timeout=timeout)
            if response.status_code == 200:
                return response, 200
            last_status = response.status_code
            if response.status_code == 404:
                return None, 404
            if response.status_code == 429:
                rate_limited += 1
                if rate_limited > rate_limit_retries:
                    return None, 429
                time.sleep(_backoff_seconds(response, rate_limited))
                # A 429 is the server asking us to slow down, not a failed
                # attempt, so it does not consume the ordinary retry budget.
                continue
        except Exception:  # noqa: BLE001 - retried below, reported if terminal
            last_status = "error"
        attempt += 1
        if attempt < retries:
            time.sleep(_backoff_seconds(response, attempt))
    return None, last_status


def _request_json(session, url: str, **kwargs):
    response, status = _request(session, url, **kwargs)
    if response is None:
        return None, status
    try:
        return response.json(), 200
    except ValueError:
        return None, "bad_json"


def _request_bytes(session, url: str, **kwargs):
    response, status = _request(session, url, **kwargs)
    if response is None:
        return None, status
    return response.content, 200


def build_record(
    accession: str,
    chembl_sequence: str,
    *,
    session,
    foldseek_binary: str,
    plddt_threshold: float,
    scratch_dir: Optional[str],
    timeout: float,
    retries: int,
    rate_limit_retries: int,
    request_delay: float = 0.0,
) -> StructureSequenceRecord:
    """Fetch, convert, and immediately discard one target's structure."""

    def fallback(status: str, note: str) -> StructureSequenceRecord:
        sequence, non_standard = masked_structure_aware_sequence(chembl_sequence)
        return StructureSequenceRecord(
            accession=accession,
            sequence=sequence,
            status=status,
            num_residues=len(chembl_sequence),
            num_masked=len(chembl_sequence),
            num_non_standard_residues=non_standard,
            plddt_threshold=plddt_threshold,
            note=note,
        )

    payload, status = _request_json(
        session,
        AFDB_PREDICTION_API.format(accession=accession),
        timeout=timeout,
        retries=retries,
        rate_limit_retries=rate_limit_retries,
    )
    if payload is None:
        return fallback(
            "no_alphafold_entry" if status == 404 else "api_error",
            f"prediction API returned {status}",
        )

    entry = select_afdb_entry(accession, payload, reference_sequence=chembl_sequence)
    if entry is None:
        return fallback(
            "no_usable_model",
            "AlphaFold has entries for this accession but none is the canonical "
            "model and none matches the ChEMBL sequence",
        )

    pdb_url = entry.get("pdbUrl")
    if not pdb_url:
        return fallback("no_pdb_url", f"entry {entry.get('modelEntityId')} has no pdbUrl")

    if request_delay > 0:
        time.sleep(request_delay)
    content, status = _request_bytes(
        session,
        pdb_url,
        timeout=timeout,
        retries=retries,
        rate_limit_retries=rate_limit_retries,
    )
    if content is None:
        return fallback("download_failed", f"{pdb_url} returned {status}")

    if scratch_dir:
        structure_path = os.path.join(
            scratch_dir, f"{accession}_{threading.get_ident()}.pdb"
        )
    else:
        handle, structure_path = tempfile.mkstemp(suffix=".pdb")
        os.close(handle)
    try:
        with open(structure_path, "wb") as handle:
            handle.write(content)
        record = structure_aware_sequence_from_pdb(
            accession,
            content.decode("utf-8", errors="replace"),
            foldseek_binary=foldseek_binary,
            structure_path=structure_path,
            source_model=entry.get("modelEntityId"),
            plddt_threshold=plddt_threshold,
            workdir=scratch_dir,
        )
    except StructureSequenceError as exc:
        return fallback("conversion_failed", str(exc))
    finally:
        # Delete the structure the moment it is no longer needed; the full set
        # would otherwise be several GB.
        try:
            os.remove(structure_path)
        except OSError:
            pass
    return record


def main() -> int:
    args = parse_args()

    if not args.foldseek or not os.path.exists(args.foldseek):
        print(
            "error: --foldseek must point at the foldseek binary "
            "(download: https://github.com/steineggerlab/foldseek)",
            file=sys.stderr,
        )
        return 2
    if args.workers < 1:
        print("error: --workers must be >= 1", file=sys.stderr)
        return 2
    if args.scratch_dir:
        os.makedirs(args.scratch_dir, exist_ok=True)

    try:
        import requests
    except ImportError:  # pragma: no cover - environment guard
        print("error: the requests package is required", file=sys.stderr)
        return 2

    targets = collect_accessions(args.split_dir)
    done, dropped = load_completed(args.output)
    if dropped:
        print(f"re-queued {dropped} record(s) that had failed transiently")
    todo = sorted(accession for accession in targets if accession not in done)
    if args.limit > 0:
        todo = todo[: args.limit]

    print(f"targets: {len(targets)}  already done: {len(done)}  to process: {len(todo)}")
    if not todo:
        print("nothing to do")
        return 0

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    work: "queue.Queue[str]" = queue.Queue()
    for accession in todo:
        work.put(accession)

    write_lock = threading.Lock()
    output_handle = open(args.output, "a", encoding="utf-8")
    counts: Dict[str, int] = {}
    processed = {"n": 0}

    def worker() -> None:
        session = requests.Session()
        while True:
            try:
                accession = work.get_nowait()
            except queue.Empty:
                return
            record = build_record(
                accession,
                targets[accession],
                session=session,
                foldseek_binary=args.foldseek,
                plddt_threshold=args.plddt_threshold,
                scratch_dir=args.scratch_dir,
                timeout=args.request_timeout,
                retries=args.retries,
                rate_limit_retries=args.rate_limit_retries,
                request_delay=args.request_delay,
            )
            with write_lock:
                output_handle.write(json.dumps(record.to_json()) + "\n")
                counts[record.status] = counts.get(record.status, 0) + 1
                processed["n"] += 1
                if processed["n"] % 100 == 0:
                    output_handle.flush()
                    print(
                        f"  {processed['n']}/{len(todo)}  {dict(sorted(counts.items()))}",
                        flush=True,
                    )

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    output_handle.flush()
    output_handle.close()

    print()
    print("status counts:")
    for status, count in sorted(counts.items()):
        marker = "" if status in TERMINAL_STATUSES else "   <- transient, re-run to retry"
        print(f"  {status:22s} {count:6d}{marker}")
    transient = sum(
        count for status, count in counts.items() if status not in TERMINAL_STATUSES
    )
    print(f"written to {os.path.abspath(args.output)}")
    if transient:
        print(
            f"\n{transient} target(s) failed transiently. Re-run the same "
            "command to retry only those."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
