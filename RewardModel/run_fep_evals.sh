#!/bin/bash
set -u
cd /home/furkan/Prot2Mol_Project/Prot2Mol/RewardModel
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate reward_model_opt
export HF_HOME=/home/furkan/.cache/huggingface TRANSFORMERS_CACHE=/home/furkan/.cache/huggingface/hub
export CUDA_VISIBLE_DEVICES=4
SMAP=reward_model/data/saprot/chembl_37_structure_sequences.jsonl
OUT=reward_model/data/fep_results
# arm:peak-val-spearman checkpoint
for a in control:12145 1_no_same_ligands:8665 2_no_similar_ligands:12124 \
         3_no_similar_proteins:6332 4_no_similar_ligands_and_proteins:11074; do
  n=${a%%:*}; c=${a##*:}
  echo "=============== $n (checkpoint-$c) ==============="
  python evaluate_fep_benchmark.py \
    --benchmark reward_model/data/fep_per_arm/fep_benchmark_${n}.parquet \
    --checkpoint outputs/fep_decon_${n}/checkpoint-${c} \
    --structure-map $SMAP --label $n --out $OUT/${n}.json || echo "FAILED: $n"
done
echo "=============== random_init floor ==============="
python evaluate_fep_benchmark.py \
  --benchmark reward_model/data/fep_per_arm/fep_benchmark_control.parquet \
  --checkpoint outputs/fep_decon_control/checkpoint-12145 \
  --structure-map $SMAP --label random_init --random-init \
  --out $OUT/random_init.json || echo "FAILED: random_init"
echo "ALL DONE"
