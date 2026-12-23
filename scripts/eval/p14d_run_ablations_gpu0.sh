#!/bin/bash
set -e
cd /scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2
source /scratch/khiem.tran@ad.wsu.edu/envs/p14_stage2/bin/activate
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0

GEN_CKPT=/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt
STEP0=/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2/outputs/p14c/adaptive_w32_h32h64_1500/policy_step0.pt
STEP1500=/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2/outputs/p14c/adaptive_w32_h32h64_1500/policy_step1500.pt
OUTDIR=outputs/p14d/ablations
BASE_SEED=1100000
N=32
mkdir -p "$OUTDIR"

run() {
  name=$1; shift
  echo "=== [GPU0] $name ==="
  python3 scripts/eval/generate_samples_setflow_budget.py \
    --checkpoint-path "$GEN_CKPT" --expected-batch 130000 \
    --base-seed $BASE_SEED --num-samples $N --device cuda:0 \
    --output-path "$OUTDIR/${name}.json" "$@"
}

run native --method native
run local_w8_h85 --method local --window 8 --budget-rounds 85
run local_w16_h85 --method local --window 16 --budget-rounds 85
run local_w32_h85 --method local --window 32 --budget-rounds 85
run adaptive_step0_w32_h64 --method local_adaptive --policy-checkpoint "$STEP0" --window 32 --budget-rounds 64
run adaptive_step1500_w32_h64 --method local_adaptive --policy-checkpoint "$STEP1500" --window 32 --budget-rounds 64

echo "GPU0 GROUP DONE"
