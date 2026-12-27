"""Tests for SaProt structure-aware protein input support."""

import json
import os

import pytest

from reward_model.data_processing.saprot_structure import (
    DEFAULT_PLDDT_THRESHOLD,
    SAPROT_AMINO_ACIDS,
    count_non_standard_residues,
    StructureSequenceError,
    StructureSequenceRecord,
    build_structure_aware_sequence,
    load_structure_sequence_map,
    masked_structure_aware_sequence,
    parse_alphafold_pdb,
    select_afdb_entry,
)


# ---------------------------------------------------------------- sequences


def test_masked_sequence_is_saprots_documented_sequence_only_form():
    # SaProt spells "structure unknown" as '#', and '#' is a real vocabulary
    # entry paired with the amino acid, not a placeholder character.
    assert masked_structure_aware_sequence("MKT") == ("M#K#T#", 0)
    assert masked_structure_aware_sequence("mkt") == ("M#K#T#", 0)


def test_masked_sequence_rejects_an_empty_protein():
    with pytest.raises(StructureSequenceError):
        masked_structure_aware_sequence("   ")


def test_non_standard_residues_become_saprots_unknown_residue_token():
    # SaProt's vocabulary has no X/U/B/Z/O token. Writing "X#" puts an
    # out-of-vocabulary token in the string, and a RUN of them collapses into a
    # single <unk>, shifting every later residue. "##" stays one token per
    # residue. This is the SaProt-vocabulary translation of the project's
    # "non-standard -> X" convention in prot2mol/core/protein_encoders.py.
    sequence, non_standard = masked_structure_aware_sequence("MXXUBZT")
    assert sequence == "M#" + "##" * 5 + "T#"
    assert non_standard == 5
    assert len(sequence) == 2 * len("MXXUBZT")


def test_non_standard_residues_keep_their_structure_letter():
    # Only the amino-acid slot is unknown; the 3Di letter is still real, and
    # "#v" is a genuine SaProt token.
    sequence, num_masked = build_structure_aware_sequence("MXT", "dvp")
    assert sequence == "Md#vTp"
    # num_masked counts STRUCTURE masking, which did not happen here.
    assert num_masked == 0


def test_count_non_standard_residues():
    assert count_non_standard_residues("MKT") == 0
    assert count_non_standard_residues("MXUBZOT") == 5
    assert count_non_standard_residues("mxt") == 1


def test_saprot_alphabet_is_the_twenty_standard_amino_acids():
    assert SAPROT_AMINO_ACIDS == frozenset("ACDEFGHIKLMNPQRSTVWY")
    for letter in "XUBZO":
        assert letter not in SAPROT_AMINO_ACIDS


def test_build_interleaves_amino_acids_with_lowercase_3di():
    sequence, num_masked = build_structure_aware_sequence("MKT", "DVP")
    assert sequence == "MdKvTp"
    assert num_masked == 0


def test_build_masks_residues_below_the_plddt_threshold():
    sequence, num_masked = build_structure_aware_sequence(
        "MKTA", "dvpq", plddt=[95.0, 69.9, 70.0, 10.0], plddt_threshold=70.0
    )
    # 69.9 and 10.0 fall below 70; exactly 70.0 does not.
    assert sequence == "MdK#TpA#"
    assert num_masked == 2


def test_build_treats_foldseek_X_as_unknown_structure():
    sequence, num_masked = build_structure_aware_sequence("MK", "dX")
    assert sequence == "MdK#"
    assert num_masked == 1


def test_build_rejects_misaligned_inputs():
    # A length mismatch here would silently shift every downstream residue's
    # structure letter by one, which is the worst possible silent corruption.
    with pytest.raises(StructureSequenceError, match="one residue to one letter"):
        build_structure_aware_sequence("MKT", "dv")
    with pytest.raises(StructureSequenceError, match="one value per residue"):
        build_structure_aware_sequence("MKT", "dvp", plddt=[90.0, 90.0])


def test_default_plddt_threshold_matches_saprots_documentation():
    assert DEFAULT_PLDDT_THRESHOLD == 70.0


# ------------------------------------------------------------ model choice


def test_select_prefers_the_canonical_model_over_isoforms():
    entries = [
        {"modelEntityId": "AF-P12345-3-F1", "sequence": "AAA"},
        {"modelEntityId": "AF-P12345-F1", "sequence": "MKT"},
        {"modelEntityId": "AF-P12345-2-F1", "sequence": "BBB"},
    ]
    chosen = select_afdb_entry("P12345", entries, reference_sequence="AAA")
    # The canonical model wins even though an isoform matches the reference
    # sequence by accident.
    assert chosen["modelEntityId"] == "AF-P12345-F1"


def test_select_prefers_the_lowest_canonical_fragment():
    entries = [
        {"modelEntityId": "AF-P12345-F2"},
        {"modelEntityId": "AF-P12345-F1"},
    ]
    assert select_afdb_entry("P12345", entries)["modelEntityId"] == "AF-P12345-F1"


def test_select_falls_back_to_an_exact_sequence_match():
    # Some viral polyproteins only have numerically-named mature-peptide
    # entries; one of them may still be the full chain we want.
    entries = [
        {"modelEntityId": "AF-0000000365832098", "sequence": "AAA"},
        {"modelEntityId": "AF-0000000365832097", "sequence": "MKT"},
    ]
    chosen = select_afdb_entry("P03300", entries, reference_sequence="MKT")
    assert chosen["modelEntityId"] == "AF-0000000365832097"


def test_select_returns_none_when_nothing_usable_is_offered():
    entries = [{"modelEntityId": "AF-0000000365832098", "sequence": "AAA"}]
    assert select_afdb_entry("P03300", entries, reference_sequence="MKT") is None
    assert select_afdb_entry("P03300", []) is None


# ------------------------------------------------------------- pdb parsing


def _atom_line(serial, name, resname, resnum, bfactor, chain="A"):
    return (
        f"ATOM  {serial:>5} {name:<4}{'':1}{resname:>3} {chain}{resnum:>4}{'':4}"
        f"{0.0:>8.3f}{0.0:>8.3f}{0.0:>8.3f}{1.0:>6.2f}{bfactor:>6.2f}"
    )


def test_parse_alphafold_pdb_reads_the_sequence_and_plddt_from_ca_atoms():
    # AlphaFold writes the per-residue pLDDT into the B-factor column.
    pdb = "\n".join(
        [
            "HEADER    TEST",
            _atom_line(1, "N", "MET", 1, 88.50),
            _atom_line(2, "CA", "MET", 1, 88.50),
            _atom_line(3, "CA", "LYS", 2, 42.10),
            _atom_line(4, "CA", "THR", 3, 97.00),
            _atom_line(5, "CA", "ALA", 1, 50.00, chain="B"),
            "TER",
        ]
    )
    sequence, plddt = parse_alphafold_pdb(pdb, chain="A")
    assert sequence == "MKT"
    assert plddt == [88.50, 42.10, 97.00]


def test_parse_alphafold_pdb_maps_unknown_residues_to_X():
    pdb = _atom_line(1, "CA", "UNK", 1, 30.0)
    sequence, _ = parse_alphafold_pdb(pdb)
    assert sequence == "X"


def test_parse_alphafold_pdb_rejects_a_chain_with_no_ca_atoms():
    with pytest.raises(StructureSequenceError, match="No CA atoms"):
        parse_alphafold_pdb(_atom_line(1, "CA", "MET", 1, 90.0), chain="Z")


# -------------------------------------------------------------- jsonl table


def test_load_structure_sequence_map_round_trips(tmp_path):
    path = tmp_path / "structures.jsonl"
    records = [
        StructureSequenceRecord("P1", "MdKv", "structure", num_residues=2),
        StructureSequenceRecord("P2", "M#K#", "no_alphafold_entry", num_residues=2),
    ]
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_json()) + "\n")

    mapping = load_structure_sequence_map(str(path))
    assert mapping == {"P1": "MdKv", "P2": "M#K#"}


def test_load_structure_sequence_map_reports_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_saprot_structure_sequences"):
        load_structure_sequence_map(str(tmp_path / "absent.jsonl"))


def test_load_structure_sequence_map_rejects_incomplete_records(tmp_path):
    path = tmp_path / "structures.jsonl"
    path.write_text(json.dumps({"accession": "P1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_structure_sequence_map(str(path))


# ------------------------------------------------- training-pipeline wiring


def _row(accession="P1", **overrides):
    row = {
        "target_chembl_id": "T1",
        "assay_id": "A1",
        "compound_id": "C1",
        "protein_accession": accession,
        "protein_sequence": "MKT",
        "compound_selfies": "[C]",
        "smiles": "C",
        "pchembl_value": 7.0,
        "binary_label": 1,
        "activity_type": "IC50",
    }
    row.update(overrides)
    return row


def test_prepare_split_rows_substitutes_the_structure_aware_sequence():
    from reward_model.training.data import _prepare_split_rows

    prepared = _prepare_split_rows(
        [_row()],
        protein_input_representation="structure_aware",
        protein_structure_sequences={"P1": "MdKvTp"},
    )
    # The encoder input is replaced wholesale; everything downstream of this
    # point is representation-blind.
    assert prepared[0]["protein_sequence"] == "MdKvTp"


def test_prepare_split_rows_keeps_plain_sequences_by_default():
    from reward_model.training.data import _prepare_split_rows

    prepared = _prepare_split_rows([_row()])
    assert prepared[0]["protein_sequence"] == "MKT"


def test_prepare_split_rows_refuses_a_target_missing_from_the_structure_table():
    from reward_model.training.data import _prepare_split_rows

    # Falling back to the plain sequence here would feed SaProt amino-acid
    # letters it cannot tokenize, silently, for an unknown fraction of rows.
    with pytest.raises(KeyError, match="No SaProt structure-aware sequence"):
        _prepare_split_rows(
            [_row(accession="P_ABSENT")],
            protein_input_representation="structure_aware",
            protein_structure_sequences={"P1": "MdKvTp"},
        )


def test_prepare_split_rows_refuses_structure_aware_without_a_table():
    from reward_model.training.data import _prepare_split_rows

    with pytest.raises(ValueError, match="requires a"):
        _prepare_split_rows([_row()], protein_input_representation="structure_aware")


def test_structure_aware_reads_the_accession_column_from_the_parquet():
    from reward_model.training.data import (
        BASE_SOURCE_PARQUET_COLUMNS,
        PROTEIN_INPUT_EXTRA_COLUMNS,
    )

    assert PROTEIN_INPUT_EXTRA_COLUMNS["sequence"] == ()
    assert PROTEIN_INPUT_EXTRA_COLUMNS["structure_aware"] == ("protein_accession",)
    assert "protein_accession" not in BASE_SOURCE_PARQUET_COLUMNS


def test_warm_start_guard_covers_the_protein_representation():
    from reward_model.training.entry import _WARM_START_ARCHITECTURE_FIELDS

    # Resuming an ESM2 checkpoint into a SaProt run would silently reuse
    # embeddings built over a different vocabulary.
    assert "protein_input_representation" in _WARM_START_ARCHITECTURE_FIELDS


def _write_config(tmp_path, *, protein_representation, structure_path=None):
    import yaml

    for split in ("train", "val", "test"):
        (tmp_path / f"{split}.parquet").write_bytes(b"")
    payload = {
        "model": {"protein_input_representation": protein_representation},
        "data": {
            "train_parquet_path": "train.parquet",
            "val_parquet_path": "val.parquet",
            "test_parquet_path": "test.parquet",
            "tokenized_dataset_dir": "tokenized",
        },
        "training": {"output_dir": "out"},
    }
    if structure_path is not None:
        payload["data"]["protein_structure_sequence_path"] = structure_path
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config_path


def test_structure_aware_config_requires_a_structure_table(tmp_path):
    from reward_model.training.config import load_reward_training_config

    config_path = _write_config(tmp_path, protein_representation="structure_aware")
    with pytest.raises(ValueError, match="protein_structure_sequence_path must point"):
        load_reward_training_config(str(config_path))


def test_plain_sequence_config_rejects_a_stray_structure_table(tmp_path):
    from reward_model.training.config import load_reward_training_config

    # Otherwise a config edited from SaProt back to ESM2 would keep a path that
    # is silently ignored, and look like it was still structure-aware.
    config_path = _write_config(
        tmp_path, protein_representation="sequence", structure_path="structures.jsonl"
    )
    with pytest.raises(ValueError, match="only used when"):
        load_reward_training_config(str(config_path))


def test_structure_table_path_is_resolved_against_the_config_directory(tmp_path):
    from reward_model.training.config import load_reward_training_config

    config_path = _write_config(
        tmp_path,
        protein_representation="structure_aware",
        structure_path="structures.jsonl",
    )
    config = load_reward_training_config(str(config_path))
    assert config.data.protein_structure_sequence_path == str(
        tmp_path / "structures.jsonl"
    )
    assert os.path.isabs(config.data.protein_structure_sequence_path)


# ------------------------------------------------------- encoder-swap configs

ENCODER_SWAP_CONFIGS = {
    "saprot_selformer": (
        "westlake-repl/SaProt_35M_AF2",
        "structure_aware",
        "HUBioDataLab/SELFormer",
        "selfies",
    ),
    "esm2_molformer": (
        "facebook/esm2_t12_35M_UR50D",
        "sequence",
        "ibm/MoLFormer-XL-both-10pct",
        "smiles",
    ),
    "saprot_molformer": (
        "westlake-repl/SaProt_35M_AF2",
        "structure_aware",
        "ibm/MoLFormer-XL-both-10pct",
        "smiles",
    ),
}


def _load_config(tag):
    from pathlib import Path

    from reward_model.training.config import load_reward_training_config

    path = (
        Path(__file__).parents[1]
        / "configs"
        / f"reward_train_fusion512_tri_rankdom_{tag}_scaffold_median.yaml"
    )
    return load_reward_training_config(str(path))


@pytest.mark.parametrize("tag", sorted(ENCODER_SWAP_CONFIGS))
def test_encoder_swap_config_selects_the_intended_encoders(tag):
    protein_repo, protein_repr, molecule_repo, molecule_repr = ENCODER_SWAP_CONFIGS[tag]
    config = _load_config(tag)

    assert config.model.protein_model_name_or_path == protein_repo
    assert config.model.protein_input_representation == protein_repr
    assert config.model.molecule_model_name_or_path == molecule_repo
    assert config.model.molecule_input_representation == molecule_repr


@pytest.mark.parametrize("tag", sorted(ENCODER_SWAP_CONFIGS))
def test_encoder_swap_config_changes_nothing_but_the_encoders(tag):
    import dataclasses
    from pathlib import Path

    from reward_model.training.config import load_reward_training_config

    baseline = load_reward_training_config(
        str(
            Path(__file__).parents[1]
            / "configs"
            / "reward_train_fusion512_tri_rankdom_scaffold_median.yaml"
        )
    )
    config = _load_config(tag)

    # The whole point of these runs is that the encoder is the only variable.
    # Anything else differing would confound the comparison against the
    # tri_rankdom baseline, so pin the permitted diff exactly.
    allowed = {
        "protein_model_name_or_path",
        "protein_input_representation",
        "molecule_model_name_or_path",
        "molecule_input_representation",
        "molecule_trust_remote_code",
        "molecule_deterministic_eval",
        "molecule_max_length",
        "molecule_attention_probs_dropout_prob",
    }
    new = dataclasses.asdict(config.model)
    old = dataclasses.asdict(baseline.model)
    differing = {key for key in old if old[key] != new[key]}
    assert differing <= allowed, f"unexpected architecture drift: {differing - allowed}"

    # Training schedule must be identical across all four arms.
    assert dataclasses.asdict(config.training) | {"output_dir": ""} == (
        dataclasses.asdict(baseline.training) | {"output_dir": ""}
    )


@pytest.mark.parametrize("tag", sorted(ENCODER_SWAP_CONFIGS))
def test_each_encoder_pair_gets_its_own_tokenized_cache(tag):
    from pathlib import Path

    from reward_model.training.config import load_reward_training_config

    baseline = load_reward_training_config(
        str(
            Path(__file__).parents[1]
            / "configs"
            / "reward_train_fusion512_tri_rankdom_scaffold_median.yaml"
        )
    )
    config = _load_config(tag)

    # Token ids are encoder-specific; reusing the ESM2/SELFormer cache would
    # silently feed one model another model's vocabulary.
    assert config.data.tokenized_dataset_dir != baseline.data.tokenized_dataset_dir
    assert tag in config.data.tokenized_dataset_dir
    assert config.training.output_dir != baseline.training.output_dir


def test_molformer_configs_omit_the_attention_dropout_it_cannot_accept():
    # MoLFormer uses linear attention: MolformerModel.__init__ raises TypeError
    # on attention_probs_dropout_prob, so the config must leave it unset.
    for tag in ("esm2_molformer", "saprot_molformer"):
        config = _load_config(tag)
        assert config.model.molecule_attention_probs_dropout_prob is None
        assert config.model.molecule_hidden_dropout_prob == pytest.approx(0.1)
        assert config.model.molecule_max_length == 202


def test_saprot_configs_point_at_the_structure_table():
    for tag in ("saprot_selformer", "saprot_molformer"):
        config = _load_config(tag)
        assert config.data.protein_structure_sequence_path is not None
        assert config.data.protein_structure_sequence_path.endswith(".jsonl")
    # The ESM2 arm must NOT carry one, or the cross-check in the loader is moot.
    assert _load_config("esm2_molformer").data.protein_structure_sequence_path is None
