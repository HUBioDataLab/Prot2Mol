#!/usr/bin/env bash
set -u
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate reward_model_opt
export HF_HOME=/home/furkan/.cache/huggingface TRANSFORMERS_CACHE=/home/furkan/.cache/huggingface/hub
export CUDA_VISIBLE_DEVICES=0

SMAP=reward_model/data/saprot/chembl_37_structure_sequences.jsonl
DATA=../dataset/processed/chembl_37/fep_decontaminated
OUT=reward_model/data/split_scores
mkdir -p "$OUT"

# peak validation-Spearman checkpoint per arm
ARMS="control:12145 1_no_same_ligands:8665 2_no_similar_ligands:12124 3_no_similar_proteins:6332 4_no_similar_ligands_and_proteins:11074"

for spec in $ARMS; do
  arm=${spec%%:*}; ck=${spec##*:}
  for split in val test; do
    o="$OUT/${arm}_${split}.parquet"
    [ -f "$o" ] && { echo "skip $arm/$split (exists)"; continue; }
    echo "=== $arm / $split ==="
    python score_splits.py \
      --parquet "$DATA/control/${split}.parquet" \
      --checkpoint "outputs/fep_decon_${arm}/checkpoint-${ck}" \
      --structure-map "$SMAP" --label "${arm}/${split}" --batch-size 64 \
      --out "$o" || echo "FAILED: $arm/$split"
  done
done
echo "ALL DONE"
