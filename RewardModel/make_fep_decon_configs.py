#!/usr/bin/env python
"""Generate one training config per FEP-decontaminated set.

Each config is byte-identical to the Model B config
(reward_train_fusion512_tri_rankdom_saprot_selformer_scaffold_median.yaml)
except for the four data/output paths, so the only variable across the five
runs is which rows were removed from the training split.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "configs",
                    "reward_train_fusion512_tri_rankdom_saprot_selformer_scaffold_median.yaml")
SETS = ["control", "1_no_same_ligands", "2_no_similar_ligands",
        "3_no_similar_proteins", "4_no_similar_ligands_and_proteins"]
HEADER = """# FEP-decontaminated arm: {name}
#
# Identical to reward_train_fusion512_tri_rankdom_saprot_selformer_scaffold_median.yaml
# except for train/val/test paths, tokenized cache and output dir. The five arms
# differ ONLY in which rows were removed from the training split, so any change in
# benchmark Spearman is attributable to the removed data and nothing else.
#
# Validation and test splits are byte-identical across all five arms.
# Built by prepare_fep_decontaminated_splits.py; see fep_decontaminated/manifest.json.
"""

def main():
    base = open(BASE).read()
    body = base.split("model:", 1)[1]
    for name in SETS:
        text = "model:" + body
        text = re.sub(r"(\n  train_parquet_path: ).*",
                      rf"\g<1>../../dataset/processed/chembl_37/fep_decontaminated/{name}/train.parquet", text)
        text = re.sub(r"(\n  val_parquet_path: ).*",
                      rf"\g<1>../../dataset/processed/chembl_37/fep_decontaminated/{name}/val.parquet", text)
        text = re.sub(r"(\n  test_parquet_path: ).*",
                      rf"\g<1>../../dataset/processed/chembl_37/fep_decontaminated/{name}/test.parquet", text)
        text = re.sub(r"(\n  tokenized_dataset_dir: ).*",
                      rf"\g<1>../reward_model/data/tokenized/fep_decon_{name}", text)
        text = re.sub(r"(\n  output_dir: ).*",
                      rf"\g<1>../outputs/fep_decon_{name}", text)
        out = os.path.join(HERE, "configs", f"reward_train_fep_decon_{name}.yaml")
        open(out, "w").write(HEADER.format(name=name) + text)
        print("wrote", os.path.relpath(out, HERE))

    # verify nothing but the five paths changed
    import difflib
    ref = open(os.path.join(HERE, "configs", "reward_train_fep_decon_control.yaml")).read()
    diff = [l for l in difflib.unified_diff(base.splitlines(), ref.splitlines(), n=0)
            if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
    changed = [l for l in diff if not l.startswith("+#")]
    print("\nlines differing from the Model B config (control arm):")
    for l in changed: print("   ", l)

if __name__ == "__main__":
    main()
