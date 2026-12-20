#!/bin/bash
# SetFlow on packed OpenWebText, same hyperparameters/architecture as the
# P11 150M LM1B run (bash_scripts/run_train_setflow_lm1b.sh with
# HIDDEN_SIZE=768/N_LAYERS=13/N_HEADS=12/MAX_DURATION=200000ba), swapped to
# a size-matched packed OWT cache (same CLS/SEP/128-token packing
# convention, built via scripts/data/build_setflow_packed_owt.py from
# OWT shards 00000-00008, ~4.3GB raw -- matched to LM1B's own ~4.3GB raw
# train corpus so token-count-per-run stays comparable).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${REPO_ROOT}" || exit
source "${REPO_ROOT}/setup_env.sh"

NUM_VISIBLE_DEVICES="${NUM_VISIBLE_DEVICES:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
RUN_DIR="${RUN_DIR:-/scratch/${USER}/blockflow_outputs}"

LENGTH=128
HIDDEN_SIZE="${HIDDEN_SIZE:-768}"
N_LAYERS="${N_LAYERS:-13}"
N_HEADS="${N_HEADS:-12}"
TOKENIZER_NAME="${TOKENIZER_NAME:-bert-base-uncased}"
VOCAB_SIZE="${VOCAB_SIZE:-30522}"
ATTN_BACKEND=sdpa
SEED="${SEED:-1234}"

DESIRED_WINDOW="${DESIRED_WINDOW:-4}"
MAX_WINDOW="${MAX_WINDOW:-8}"
ORDER_GRID_STEPS="${ORDER_GRID_STEPS:-128}"
NUM_FLOW_STEPS="${NUM_FLOW_STEPS:-16}"

# Size-matched packed OWT cache (see scripts/data/build_setflow_packed_owt.py).
OWT_TRAIN_PATH="${OWT_TRAIN_PATH:-/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_train_bs128_packed_setflow.dat}"
OWT_EVAL_PATH="${OWT_EVAL_PATH:-/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_eval_bs128_packed_setflow.dat}"

LR=3e-4
WARMUP_DURATION="${WARMUP_DURATION:-2500ba}"
BATCH_SIZE="${BATCH_SIZE:-512}"
MAX_DURATION="${MAX_DURATION:-200000ba}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000ba}"
EVAL_INTERVAL="${EVAL_INTERVAL:-5000ba}"

PRETRAINED_MODEL_NAME_OR_PATH=null

RUN_NAME="${RUN_NAME:-setflow_p13_owt_packed_150m_200k_seed${SEED}}"

GPU_TYPE=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -E 's/.*(A[0-9]+|H100|A6000).*/\1/' | head -n 1)
if [[ -n "${MICRO_BATCH_SIZE:-}" ]]; then
    :
elif [[ "$GPU_TYPE" == "A100" || "$GPU_TYPE" == "H100" ]]; then
    MICRO_BATCH_SIZE=256
elif [[ "$GPU_TYPE" == "A6000" ]]; then
    MICRO_BATCH_SIZE=32
else
    MICRO_BATCH_SIZE=8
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

echo "=== SetFlow OWT (P13) launch ==="
echo "run_name=${RUN_NAME} run_dir=${RUN_DIR}/${RUN_NAME}"
echo "effective_batch=${BATCH_SIZE} = micro(${MICRO_BATCH_SIZE}) * devices(${NUM_VISIBLE_DEVICES}) * grad_accum(${GRAD_ACCUM})"
echo "train_path=${OWT_TRAIN_PATH}"
echo "eval_path=${OWT_EVAL_PATH}"

composer -n ${NUM_VISIBLE_DEVICES} scripts/composer_scripts/train_discrete_denoiser.py \
  run_name=${RUN_NAME} \
  seed=${SEED} \
  pretrained_model_name_or_path=${PRETRAINED_MODEL_NAME_OR_PATH} \
  tokenizer=autotokenizer \
  tokenizer.pretrained_model_name_or_path=${TOKENIZER_NAME} \
  collator=blockflow \
  collator@eval_collator=blockflow \
  dataset@train_dataset=owt_train_setflow_packed \
  dataset@eval_dataset=owt_eval_setflow_packed \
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
