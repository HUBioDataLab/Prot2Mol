#!/usr/bin/env python3
"""Convert the RewardModel SaProt sequence table into the GRPO mapping Parquet.

``RewardModel/prepare_saprot_structure_sequences.py`` already downloads the
AlphaFold models and runs Foldseek, writing one JSON object per protein. The
GRPO trainer wants the same information as a Parquet with
``protein_accession`` and ``structure_aware_sequence`` columns, so this script
converts rather than recomputes.

Every row is validated the way ``grpo_train.load_unique_training_proteins``
validates it: even length, uppercase amino acids at even positions, lowercase
or ``#`` at odd positions, and - when a split Parquet is given - an amino-acid
track that matches that split's ``protein_sequence`` exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def looks_like_structure_aware(value: str) -> bool:
    if not value or any(ch.isspace() for ch in value) or len(value) % 2:
        return False
    return all(ch.isupper() for ch in value[0::2]) and all(
        ch.islower() or ch == "#" for ch in value[1::2]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", required=True, help="SaProt structure sequence JSONL")
    parser.add_argument("--output", required=True, help="Destination Parquet")
    parser.add_argument(
        "--verify-against",
        default=None,
        help="Optional split Parquet whose protein_sequence must match the AA track",
    )
    parser.add_argument("--accession-key", default="accession")
    parser.add_argument("--sequence-key", default="sequence")
    parser.add_argument(
        "--skip-malformed",
        action="store_true",
        help=(
            "Drop rows whose amino-acid track is not pure uppercase instead of "
            "failing. Proteins with no AlphaFold entry can carry '#' in the "
            "residue track; dropping them is safe because the GRPO loader "
            "raises loudly for any requested protein the mapping is missing"
        ),
    )
    args = parser.parse_args(argv)

    rows: dict[str, str] = {}
    skipped: list[str] = []
    with open(args.jsonl, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            accession = str(record[args.accession_key]).strip()
            sequence = str(record[args.sequence_key]).strip()
            if not accession or not sequence:
                raise ValueError(f"{args.jsonl}:{line_number} has an empty field")
            if not looks_like_structure_aware(sequence):
                if args.skip_malformed:
                    skipped.append(accession)
                    continue
                raise ValueError(
                    f"{args.jsonl}:{line_number} ({accession}) is not a SaProt "
                    "residue/3Di paired sequence"
                )
            previous = rows.setdefault(accession, sequence)
            if previous != sequence:
                raise ValueError(f"{accession} maps to two different sequences")

    if args.verify_against:
        split = pd.read_parquet(
            args.verify_against, columns=["protein_accession", "protein_sequence"]
        ).drop_duplicates("protein_accession")
        missing = sorted(set(split.protein_accession) - set(rows))
        if missing:
            dropped = sorted(set(missing) & set(skipped))
            if len(dropped) != len(missing):
                raise ValueError(
                    f"{len(missing)} split proteins have no structure-aware "
                    f"sequence; examples: {sorted(set(missing) - set(skipped))[:5]}"
                )
            print(
                f"note: {len(dropped)} split proteins were dropped as malformed "
                f"and are absent from the mapping: {dropped[:5]}"
            )
        split = split[split.protein_accession.isin(rows)]
        mismatched = [
            accession
            for accession, sequence in zip(
                split.protein_accession, split.protein_sequence
            )
            if rows[accession][0::2] != str(sequence).strip().upper()
        ]
        if mismatched:
            if not args.skip_malformed:
                raise ValueError(
                    f"{len(mismatched)} proteins have an amino-acid track that "
                    f"does not match the split; examples: {mismatched[:5]}"
                )
            # AlphaFold served a different isoform than the split records. A
            # row like this cannot be used, so drop it: the GRPO loader then
            # raises "mapping is incomplete" if anyone ever requests one.
            print(
                f"note: dropping {len(mismatched)} proteins whose AlphaFold "
                f"sequence differs from the split: {sorted(mismatched)[:5]}"
            )
            for accession in mismatched:
                rows.pop(accession, None)
            skipped.extend(mismatched)
            split = split[split.protein_accession.isin(rows)]
        print(
            f"verified {len(split):,} split proteins: present and AA tracks match"
        )

    frame = pd.DataFrame(
        sorted(rows.items()), columns=["protein_accession", "structure_aware_sequence"]
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination, index=False)
    if skipped:
        print(f"skipped {len(skipped)} malformed rows: {sorted(skipped)[:5]} ...")
    print(f"wrote {len(frame):,} proteins to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
