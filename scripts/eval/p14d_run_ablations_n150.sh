#!/bin/bash
set -e
cd /scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2
source /scratch/khiem.tran@ad.wsu.edu/envs/p14_stage2/bin/activate
export PYTHONPATH=.

GEN_CKPT=/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/BlockFlow/setflow_p11_lm1b_packed_150m_ep9-ba130000-rank0.pt
STEP0=/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2/outputs/p14c/adaptive_w32_h32h64_1500/policy_step0.pt
STEP1500=/scratch/khiem.tran@ad.wsu.edu/blockflow_p14_stage2/outputs/p14c/adaptive_w32_h32h64_1500/policy_step1500.pt
OUTDIR=outputs/p14d/ablations_n150
BASE_SEED=1100000
N=150
mkdir -p "$OUTDIR"

GPU=$1
shift

run() {
  name=$1; shift
  echo "=== [GPU$GPU n150] $name ==="
  CUDA_VISIBLE_DEVICES=$GPU python3 scripts/eval/generate_samples_setflow_budget.py \
    --checkpoint-path "$GEN_CKPT" --expected-batch 130000 \
    --base-seed $BASE_SEED --num-samples $N --device cuda:0 \
    --output-path "$OUTDIR/${name}.json" "$@"
}

for arm in "$@"; do
  case $arm in
    native) run native --method native ;;
    local_w16_h85) run local_w16_h85 --method local --window 16 --budget-rounds 85 ;;
    adaptive_step0_w16_h85) run adaptive_step0_w16_h85 --method local_adaptive --policy-checkpoint "$STEP0" --window 16 --budget-rounds 85 ;;
    adaptive_step0_w32_h85) run adaptive_step0_w32_h85 --method local_adaptive --policy-checkpoint "$STEP0" --window 32 --budget-rounds 85 ;;
    adaptive_step1500_w32_h64) run adaptive_step1500_w32_h64 --method local_adaptive --policy-checkpoint "$STEP1500" --window 32 --budget-rounds 64 ;;
    adaptive_step1500_w32_h64_random_position) run adaptive_step1500_w32_h64_random_position --method local_adaptive --policy-checkpoint "$STEP1500" --window 32 --budget-rounds 64 --embedding-intervention random_position ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
done
echo "GPU$GPU N150 DONE"
