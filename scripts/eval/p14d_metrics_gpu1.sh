#!/bin/bash
set -e
cd /scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2
source /scratch/khiem.tran@ad.wsu.edu/envs/p14_stage2/bin/activate
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=1

ARMS="adaptive_step1500_w32_h64_random_position adaptive_step1500_w32_h64_zero adaptive_step1500_w32_h85 local_w16_h85 local_w32_h85 local_w8_h85 native"

for name in $ARMS; do
  echo "=== [GPU1] $name clean ppl ==="
  python3 scripts/eval/compute_gen_ppl.py \
    --samples-path outputs/p14d/metrics/ablations/${name}_samples.json \
    --output-path outputs/p14d/metrics/ablations/${name}_cleanppl.json \
    --model-name gpt2-large --device cuda:0
  echo "=== [GPU1] $name flm ppl ==="
  python3 scripts/eval/compute_gen_ppl_flm.py \
    --samples-path outputs/p14d/ablations/${name}.json \
    --output-path outputs/p14d/metrics/ablations/${name}_flmppl.json \
    --eval-model-name gpt2-large --max-length 128 --reference-group-size 32 --scoring-batch-size 8 \
    --device cuda:0
done
echo "GPU1 METRICS DONE"
