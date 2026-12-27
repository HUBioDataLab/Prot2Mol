"""Build SaProt structure-aware protein sequences from AlphaFold DB structures.

SaProt consumes a *structure-aware* sequence: one token per residue, where each
token is the amino acid letter followed by the lowercase foldseek 3Di letter for
that residue, e.g. ``"M#EvVpQpL#"``. ``#`` is SaProt's "structure unknown"
placeholder and is a real vocabulary entry (``A#``, ``C#``, ...), not padding.

This module owns the pure, testable pieces of that conversion:

* choosing which AlphaFold DB model to use for a UniProt accession,
* reading per-residue pLDDT out of an AlphaFold PDB file,
* running foldseek to get the 3Di string,
* interleaving amino acids with 3Di letters, masking low-confidence residues,
* the all-``#`` fallback for targets with no usable structure.

The network-facing driver lives in ``prepare_saprot_structure_sequences.py``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# SaProt's placeholder for "unknown". It is a real vocabulary entry in BOTH
# slots of a token: "A#" is alanine with unknown structure, "#a" is an unknown
# residue with 3Di letter 'a', and "##" is unknown on both axes.
UNKNOWN_STRUCTURE_LETTER = "#"

# SaProt's vocabulary covers exactly these 20 amino acids plus "#". Unlike ESM2
# and ProtT5 it has no X/U/B/Z/O token, so the project convention of folding
# non-standard residues into "X" (prot2mol/core/protein_encoders.py) cannot be
# applied literally here: "X#" is out of vocabulary, and a RUN of out-of-
# vocabulary residues collapses into a single <unk>, shifting every residue
# after it. Mapping them to SaProt's own unknown-residue marker instead keeps
# the one-token-per-residue alignment exact.
SAPROT_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

# SaProt's own README: "Note masking lower pLDDT regions for AF2 structures is
# beneficial" and "# represents lower plDDT regions (plddt < 70)". AlphaFold
# itself calls < 70 "low" and < 50 "very low".
DEFAULT_PLDDT_THRESHOLD = 70.0

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    # Non-standard residues AlphaFold may emit; SaProt's vocabulary has no
    # token for them, so they are reported as X and treated as unknown.
    "SEC": "U", "PYL": "O", "ASX": "B", "GLX": "Z", "XAA": "X", "UNK": "X",
}


class StructureSequenceError(RuntimeError):
    """Raised when a structure cannot be converted into a SaProt sequence."""


@dataclass(frozen=True)
class StructureSequenceRecord:
    """One target's structure-aware sequence plus the provenance to audit it."""

    accession: str
    sequence: str
    status: str
    source_model: Optional[str] = None
    num_residues: int = 0
    num_masked: int = 0
    num_non_standard_residues: int = 0
    plddt_threshold: Optional[float] = None
    note: Optional[str] = None

    @property
    def masked_fraction(self) -> float:
        if self.num_residues <= 0:
            return 0.0
        return self.num_masked / self.num_residues

    def to_json(self) -> Dict[str, Any]:
        return {
            "accession": self.accession,
            "sequence": self.sequence,
            "status": self.status,
            "source_model": self.source_model,
            "num_residues": self.num_residues,
            "num_masked": self.num_masked,
            "num_non_standard_residues": self.num_non_standard_residues,
            "masked_fraction": round(self.masked_fraction, 6),
            "plddt_threshold": self.plddt_threshold,
            "note": self.note,
        }


def _saprot_residue_letter(residue: str) -> str:
    """Map one amino acid onto SaProt's vocabulary, or onto its unknown marker."""
    return residue if residue in SAPROT_AMINO_ACIDS else UNKNOWN_STRUCTURE_LETTER


def count_non_standard_residues(amino_acids: str) -> int:
    """How many residues SaProt has no amino-acid token for."""
    return sum(
        1
        for residue in str(amino_acids).strip().upper()
        if residue not in SAPROT_AMINO_ACIDS
    )


def masked_structure_aware_sequence(amino_acids: str) -> Tuple[str, int]:
    """Fallback for targets with no usable structure: every 3Di letter is ``#``.

    This is SaProt's documented sequence-only mode. The amino-acid sequence is
    preserved, so the row stays comparable with the ESM2 arm; only the structure
    channel is empty. Residues outside SaProt's 20-letter alphabet become ``##``.

    Returns ``(sequence, num_non_standard_residues)``.
    """
    cleaned = str(amino_acids).strip().upper()
    if not cleaned:
        raise StructureSequenceError("amino-acid sequence must be non-empty")
    non_standard = count_non_standard_residues(cleaned)
    sequence = "".join(
        _saprot_residue_letter(residue) + UNKNOWN_STRUCTURE_LETTER
        for residue in cleaned
    )
    return sequence, non_standard


def build_structure_aware_sequence(
    amino_acids: str,
    structure_letters: str,
    *,
    plddt: Optional[Sequence[float]] = None,
    plddt_threshold: float = DEFAULT_PLDDT_THRESHOLD,
) -> Tuple[str, int]:
    """Interleave amino acids with 3Di letters, masking low-confidence residues.

    Returns ``(sequence, num_masked)``. ``num_masked`` counts residues whose 3Di
    letter was replaced by ``#`` - either because foldseek emitted ``X``/``#``
    for it, or because its pLDDT fell below ``plddt_threshold``.
    """
    amino_acids = str(amino_acids).strip().upper()
    structure_letters = str(structure_letters).strip()
    if len(amino_acids) != len(structure_letters):
        raise StructureSequenceError(
            "amino-acid and 3Di sequences must align one residue to one letter: "
            f"{len(amino_acids)} residues vs {len(structure_letters)} 3Di letters"
        )
    if not amino_acids:
        raise StructureSequenceError("amino-acid sequence must be non-empty")
    if plddt is not None and len(plddt) != len(amino_acids):
        raise StructureSequenceError(
            "pLDDT array must have one value per residue: "
            f"{len(plddt)} values vs {len(amino_acids)} residues"
        )

    tokens: List[str] = []
    num_masked = 0
    for index, (residue, structure_letter) in enumerate(
        zip(amino_acids, structure_letters)
    ):
        residue = _saprot_residue_letter(residue)
        letter = structure_letter.lower()
        # foldseek emits X for residues it could not describe; SaProt spells
        # that same idea as #.
        if letter in {"x", UNKNOWN_STRUCTURE_LETTER}:
            letter = UNKNOWN_STRUCTURE_LETTER
        if plddt is not None and float(plddt[index]) < plddt_threshold:
            letter = UNKNOWN_STRUCTURE_LETTER
        if letter == UNKNOWN_STRUCTURE_LETTER:
            num_masked += 1
        tokens.append(residue + letter)
    return "".join(tokens), num_masked


def select_afdb_entry(
    accession: str,
    entries: Sequence[Mapping[str, Any]],
    reference_sequence: Optional[str] = None,
) -> Optional[Mapping[str, Any]]:
    """Pick which AlphaFold DB prediction to use for a UniProt accession.

    AFDB's prediction API returns the canonical model plus one entry per UniProt
    isoform (``AF-P12345-2-F1``, ``AF-P12345-3-F1``, ...) and, for some viral
    polyproteins, only numerically-named mature-peptide chunks. Preference
    order:

    1. the canonical model ``AF-<accession>-F<n>`` (lowest fragment number),
    2. failing that, any entry whose sequence equals ``reference_sequence``,
    3. otherwise ``None`` - caller falls back to an all-``#`` sequence.
    """
    canonical_pattern = re.compile(rf"^AF-{re.escape(accession)}-F(\d+)$")
    canonical: List[Tuple[int, Mapping[str, Any]]] = []
    for entry in entries:
        match = canonical_pattern.match(str(entry.get("modelEntityId") or ""))
        if match is not None:
            canonical.append((int(match.group(1)), entry))
    if canonical:
        canonical.sort(key=lambda item: item[0])
        return canonical[0][1]

    if reference_sequence is not None:
        for entry in entries:
            if entry.get("sequence") == reference_sequence:
                return entry
    return None


def parse_alphafold_pdb(pdb_text: str, chain: str = "A") -> Tuple[str, List[float]]:
    """Read the amino-acid sequence and per-residue pLDDT from an AlphaFold PDB.

    AlphaFold writes the per-residue pLDDT into the B-factor column, identical
    for every atom of a residue, so the CA atoms alone carry the full array.
    """
    sequence: List[str] = []
    plddt: List[float] = []
    seen_residues: set = set()
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        if atom_name != "CA":
            continue
        if line[21:22].strip() != chain:
            continue
        # Residue identity is (sequence number, insertion code); AlphaFold never
        # uses insertion codes or altlocs, but guard anyway so a duplicate CA
        # cannot silently double-count a residue.
        residue_key = (line[22:27], line[16:17])
        if residue_key in seen_residues:
            continue
        seen_residues.add(residue_key)
        residue_name = line[17:20].strip().upper()
        sequence.append(THREE_TO_ONE.get(residue_name, "X"))
        try:
            plddt.append(float(line[60:66]))
        except ValueError as exc:
            raise StructureSequenceError(
                f"Could not read a B-factor (pLDDT) from PDB line: {line!r}"
            ) from exc
    if not sequence:
        raise StructureSequenceError(
            f"No CA atoms found for chain {chain!r} in the supplied PDB text"
        )
    return "".join(sequence), plddt


def run_foldseek_3di(
    foldseek_binary: str,
    structure_path: str,
    *,
    workdir: Optional[str] = None,
    timeout: Optional[float] = 600.0,
) -> Dict[str, Tuple[str, str]]:
    """Run ``foldseek structureto3didescriptor``; return ``{chain: (seq, 3Di)}``."""
    if not os.path.exists(foldseek_binary):
        raise StructureSequenceError(f"foldseek binary not found: {foldseek_binary}")
    if not os.path.exists(structure_path):
        raise StructureSequenceError(f"structure file not found: {structure_path}")

    with tempfile.TemporaryDirectory(dir=workdir) as tmp_dir:
        output_path = os.path.join(tmp_dir, "descriptor.tsv")
        command = [
            foldseek_binary,
            "structureto3didescriptor",
            "-v",
            "0",
            "--threads",
            "1",
            "--chain-name-mode",
            "1",
            structure_path,
            output_path,
        ]
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        if completed.returncode != 0:
            raise StructureSequenceError(
                "foldseek structureto3didescriptor failed for "
                f"{structure_path}: {completed.stderr.decode(errors='replace').strip()}"
            )
        if not os.path.exists(output_path):
            raise StructureSequenceError(
                f"foldseek produced no descriptor output for {structure_path}"
            )
        with open(output_path, "r", encoding="utf-8") as handle:
            raw_lines = handle.read().splitlines()

    structure_name = os.path.basename(structure_path)
    parsed: Dict[str, Tuple[str, str]] = {}
    for line in raw_lines:
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            raise StructureSequenceError(
                f"Unexpected foldseek descriptor row for {structure_path}: {line!r}"
            )
        descriptor, sequence, structure_letters = fields[:3]
        # --chain-name-mode 1 makes the descriptor "<file>_<chain> <title>".
        name_and_chain = descriptor.split(" ", 1)[0]
        chain = name_and_chain.replace(structure_name, "").split("_")[-1]
        parsed.setdefault(chain, (sequence, structure_letters))
    if not parsed:
        raise StructureSequenceError(
            f"foldseek returned no chains for {structure_path}"
        )
    return parsed


def structure_aware_sequence_from_pdb(
    accession: str,
    pdb_text: str,
    *,
    foldseek_binary: str,
    structure_path: str,
    source_model: Optional[str] = None,
    chain: str = "A",
    plddt_threshold: float = DEFAULT_PLDDT_THRESHOLD,
    workdir: Optional[str] = None,
) -> StructureSequenceRecord:
    """Convert one downloaded AlphaFold PDB into a SaProt structure-aware sequence.

    ``pdb_text`` and ``structure_path`` must be the same file: the text is parsed
    here for pLDDT, the path is handed to foldseek for the 3Di string.
    """
    chains = run_foldseek_3di(
        foldseek_binary, structure_path, workdir=workdir
    )
    if chain not in chains:
        if len(chains) != 1:
            raise StructureSequenceError(
                f"{accession}: chain {chain!r} absent and foldseek returned "
                f"{sorted(chains)} - cannot pick one unambiguously"
            )
        chain = next(iter(chains))
    foldseek_sequence, structure_letters = chains[chain]

    pdb_sequence, plddt = parse_alphafold_pdb(pdb_text, chain=chain)
    if pdb_sequence != foldseek_sequence:
        raise StructureSequenceError(
            f"{accession}: the sequence foldseek parsed does not match the one "
            "read from the PDB, so pLDDT values cannot be aligned to 3Di "
            f"letters ({len(foldseek_sequence)} vs {len(pdb_sequence)} residues)"
        )

    sequence, num_masked = build_structure_aware_sequence(
        foldseek_sequence,
        structure_letters,
        plddt=plddt,
        plddt_threshold=plddt_threshold,
    )
    return StructureSequenceRecord(
        accession=accession,
        sequence=sequence,
        status="structure",
        source_model=source_model,
        num_residues=len(foldseek_sequence),
        num_masked=num_masked,
        num_non_standard_residues=count_non_standard_residues(foldseek_sequence),
        plddt_threshold=plddt_threshold,
    )


def load_structure_sequence_map(path: str) -> Dict[str, str]:
    """Load ``accession -> structure-aware sequence`` from a prepared JSONL file."""
    resolved_path = os.path.abspath(path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(
            "SaProt structure-aware sequence file not found: "
            f"{resolved_path}. Run prepare_saprot_structure_sequences.py first."
        )
    mapping: Dict[str, str] = {}
    with open(resolved_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON on line {line_number} of {resolved_path}"
                ) from exc
            accession = record.get("accession")
            sequence = record.get("sequence")
            if not accession or not sequence:
                raise ValueError(
                    f"Line {line_number} of {resolved_path} is missing "
                    "'accession' or 'sequence'"
                )
            mapping[str(accession)] = str(sequence)
    if not mapping:
        raise ValueError(f"No records found in {resolved_path}")
    return mapping


def write_structure_sequence_records(
    path: str,
    records: Iterable[StructureSequenceRecord],
    *,
    append: bool = False,
) -> int:
    """Write records as JSONL; returns how many were written."""
    resolved_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(resolved_path) or ".", exist_ok=True)
    count = 0
    with open(resolved_path, "a" if append else "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_json()) + "\n")
            count += 1
    return count
