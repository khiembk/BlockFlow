#!/bin/bash
# SetFlow P13: standard OpenWebText Stage 1 pretraining, GPT-2 tokenizer,
# length 1024, FLM-protocol packed data (see
# scripts/data/build_setflow_packed_owt_gpt2.py, docs/p13_owt_stage1.md).
# NOT size-matched/length-128/BERT-tokenized -- that experiment (the
# previous version of this file) was replaced entirely per this task's
# explicit requirement. Model depth is REDUCED from the LM1B 150M run's 13
# layers to 9 (hidden_size/n_heads unchanged) to compensate for GPT-2's
# larger tied embedding/output matrix (50258 x 768 vs BERT's 30522 x 768)
# and land close to 150M total params -- see docs/p13_owt_stage1.md Sec 2
# for the measured parameter count at each depth considered.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${REPO_ROOT}" || exit
source "${REPO_ROOT}/setup_env.sh"

NUM_VISIBLE_DEVICES="${NUM_VISIBLE_DEVICES:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
RUN_DIR="${RUN_DIR:-/scratch/${USER}/blockflow_outputs}"

LENGTH=1024
HIDDEN_SIZE="${HIDDEN_SIZE:-768}"
N_LAYERS="${N_LAYERS:-9}"
N_HEADS="${N_HEADS:-12}"
TOKENIZER_NAME="${TOKENIZER_NAME:-gpt2}"
# Effective vocab AFTER scripts.utils.maybe_add_missing_special_tokens adds
# a mask_token slot (GPT-2 has none natively) -- NOT raw GPT-2's 50257.
# Verify with: PYTHONPATH=. python -c "from transformers import
# AutoTokenizer; from scripts.utils import
# maybe_add_missing_special_tokens; print(len(maybe_add_missing_special_
# tokens(AutoTokenizer.from_pretrained('gpt2'))))" -- must match whatever
# this prints EXACTLY, or the embedding/output head and the tokenizer will
# disagree on vocab size (crashes loudly at the first forward pass, not a
# silent corruption -- see docs/p13_owt_stage1.md Sec 2).
VOCAB_SIZE="${VOCAB_SIZE:-50258}"
ATTN_BACKEND=sdpa
SEED="${SEED:-1234}"

DESIRED_WINDOW="${DESIRED_WINDOW:-4}"
MAX_WINDOW="${MAX_WINDOW:-8}"
# NOT scaled to LENGTH=1024 -- this is the planner's time-grid discretization
# granularity (Sec 6.2), architecturally independent of sequence length,
# per this task's explicit instruction not to confuse the two.
ORDER_GRID_STEPS="${ORDER_GRID_STEPS:-128}"
NUM_FLOW_STEPS="${NUM_FLOW_STEPS:-16}"

OWT_TRAIN_PATH="${OWT_TRAIN_PATH:-/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_train_bs1024_packed_setflow_gpt2.dat}"
OWT_EVAL_PATH="${OWT_EVAL_PATH:-/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_valid_bs1024_packed_setflow_gpt2.dat}"

LR=3e-4
WARMUP_DURATION="${WARMUP_DURATION:-2500ba}"
BATCH_SIZE="${BATCH_SIZE:-512}"
MAX_DURATION="${MAX_DURATION:-100000ba}"
SAVE_INTERVAL="${SAVE_INTERVAL:-10000ba}"
EVAL_INTERVAL="${EVAL_INTERVAL:-10000ba}"

PRETRAINED_MODEL_NAME_OR_PATH=null

RUN_NAME="${RUN_NAME:-setflow_p13_owt_gpt2_1024_150m_100k_seed${SEED}}"

# Measured on a single A100 (docs/p13_owt_stage1.md Sec 3): micro_bs=16 ->
# ~32.5GB peak, well under 80GB, vs. micro_bs=32's ~63GB (too close to the
# limit on a SHARED GPU where other jobs may also be running). Do NOT
# reuse the LM1B launcher's micro_bs=256 default -- a length-1024 dual-copy
# example is (2x1024-1)=2047 positions with dense 50258-wide noise tensors,
# roughly 16x the attention cost of LM1B's length-128 rows at the same
# batch size.
if [[ -n "${MICRO_BATCH_SIZE:-}" ]]; then
    :
else
    MICRO_BATCH_SIZE=16
fi
NUM_WORKERS="${NUM_WORKERS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DISABLE_WANDB="${DISABLE_WANDB:-true}"
LOGGER_OVERRIDE="composer.loggers.name=${RUN_NAME}"
if [[ "${DISABLE_WANDB}" == "true" ]]; then
    LOGGER_OVERRIDE="composer.loggers=null"
fi

GRAD_ACCUM=$(( BATCH_SIZE / NUM_VISIBLE_DEVICES / MICRO_BATCH_SIZE ))
if [[ "${GRAD_ACCUM}" -lt 1 ]]; then
    echo "ERROR: BATCH_SIZE=${BATCH_SIZE} / NUM_VISIBLE_DEVICES=${NUM_VISIBLE_DEVICES} / MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE} < 1 -- not an exact integer effective-batch split." >&2
    exit 1
fi
if [[ $(( MICRO_BATCH_SIZE * NUM_VISIBLE_DEVICES * GRAD_ACCUM )) -ne "${BATCH_SIZE}" ]]; then
    echo "ERROR: MICRO_BATCH_SIZE * NUM_VISIBLE_DEVICES * GRAD_ACCUM must exactly equal BATCH_SIZE (no silent rounding)." >&2
    exit 1
fi

echo "=== SetFlow OWT Stage1 (P13) launch ==="
echo "run_name=${RUN_NAME} run_dir=${RUN_DIR}/${RUN_NAME}"
echo "effective_batch=${BATCH_SIZE} = micro(${MICRO_BATCH_SIZE}) * devices(${NUM_VISIBLE_DEVICES}) * grad_accum(${GRAD_ACCUM})"
echo "train_path=${OWT_TRAIN_PATH}"
echo "eval_path=${OWT_EVAL_PATH}"
echo "vocab_size=${VOCAB_SIZE} length=${LENGTH} hidden=${HIDDEN_SIZE} layers=${N_LAYERS} heads=${N_HEADS}"

composer -n ${NUM_VISIBLE_DEVICES} scripts/composer_scripts/train_discrete_denoiser.py \
  run_name=${RUN_NAME} \
  seed=${SEED} \
  pretrained_model_name_or_path=${PRETRAINED_MODEL_NAME_OR_PATH} \
  tokenizer=autotokenizer \
  tokenizer.pretrained_model_name_or_path=${TOKENIZER_NAME} \
  collator=blockflow \
  collator@eval_collator=blockflow \
  dataset@train_dataset=owt_train_setflow_packed_gpt2 \
  dataset@eval_dataset=owt_eval_setflow_packed_gpt2 \
  train_dataset.dataset_path=${OWT_TRAIN_PATH} \
  eval_dataset.dataset_path=${OWT_EVAL_PATH} \
  model=setflow \
  pretrained_model_name_or_path=null \
  model.config.length=${LENGTH} \
  model.config.ordering_horizon=${LENGTH} \
  model.config.desired_window=${DESIRED_WINDOW} \
  model.config.max_window=${MAX_WINDOW} \
  model.config.order_grid_steps=${ORDER_GRID_STEPS} \
  model.config.num_flow_steps=${NUM_FLOW_STEPS} \
  model.config.attn_backend=${ATTN_BACKEND} \
  model/backbone@model.config.backbone_config=dit_continuous \
  model.config.backbone_config.hidden_size=${HIDDEN_SIZE} \
  model.config.backbone_config.num_layers=${N_LAYERS} \
  model.config.backbone_config.n_heads=${N_HEADS} \
  model.config.backbone_config.vocab_size=${VOCAB_SIZE} \
  model.config.backbone_config.attn_backend=${ATTN_BACKEND} \
  model.config.backbone_config.pretrained_embedding_model=null \
  model.config.backbone_config.continuous_embedding_type=shared_linear \
  training.compile_backbone=false \
  training.antithetic_sampling=false \
  training.global_batch_size=${BATCH_SIZE} \
  training.grad_accum=${GRAD_ACCUM} \
  eval_dataloader.batch_size=${MICRO_BATCH_SIZE} \
  block_size=${LENGTH} \
  eval_block_size=${LENGTH} \
  window_size=null \
  composer.optimizer.lr=${LR} \
  composer/lr_scheduler=cosine_annealing_with_warmup \
  composer.lr_scheduler.t_warmup=${WARMUP_DURATION} \
  composer.lr_scheduler.t_max=${MAX_DURATION} \
  composer.lr_scheduler.alpha_f=0.0 \
  composer.trainer.max_duration=${MAX_DURATION} \
  composer.trainer.save_interval=${SAVE_INTERVAL} \
  composer.trainer.eval_interval=${EVAL_INTERVAL} \
  composer.trainer.save_num_checkpoints_to_keep=-1 \
  composer/callbacks=[hf_compatible_checkpointing,lr_monitor,runtime_estimator,save_best_checkpointing,speed_monitor] \
  composer.callbacks.hf_compatible_checkpointing.disable_hf=true \
  ${LOGGER_OVERRIDE} \
  train_dataloader.num_workers=${NUM_WORKERS} \
  hydra.run.dir=${RUN_DIR}/${RUN_NAME}
