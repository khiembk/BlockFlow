#!/bin/bash
# P13 OWT stage 1 extension: continues setflow_p13_owt_gpt2_1024_150m_100k_seed1234
# from the completed 100k-step checkpoint (ep5-ba100000-rank0.pt, EMA weights
# already swapped into state["model"] -- see docs/owt-stage1.md's
# best-rank0.pt-vs-latest-rank0.pt caveat, NOT best-rank0.pt) out to 200k
# total steps. See docs/owt-stage1.md for why: the checkpoint-trend eval at
# 25k/50k/75k/100k showed a genuine (if decelerating) recovery from a
# mid-training repetition collapse, tracking the still-slowly-improving
# eval loss -- training more is a reasonable, low-risk next step given that
# trend, though not a guaranteed fix.
#
# Mirrors resume_train_setflow_owt_ba20000.sh's exact hyperparameters
# (2 GPUs, micro_batch_size=32, same architecture/schedule config) with
# three changes: load_path -> ep5-ba100000-rank0.pt, and
# composer.trainer.max_duration / composer.lr_scheduler.t_max both
# extended from 100000ba to 200000ba -- the original cosine schedule had
# already fully decayed to alpha_f=0.0 by ba100000, so simply raising
# max_duration without also raising t_max would train for 100k more steps
# at an LR frozen near zero (a no-op). Re-targeting t_max to 200000ba
# re-opens a real decay runway from the current point to the new horizon.
# Same run_name/hydra.run.dir as before, so new checkpoints append into
# the existing checkpoints/ directory (continuity, not a fresh run).
set -e
cd /home.na1/ad.wsu.edu/khiem.tran/pvt/BlockFlow
source setup_env.sh

RUN_NAME=setflow_p13_owt_gpt2_1024_150m_100k_seed1234
RUN_DIR=/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs
LOAD_PATH="${RUN_DIR}/${RUN_NAME}/checkpoints/ep5-ba100000-rank0.pt"

if [[ ! -f "${LOAD_PATH}" ]]; then
  echo "ERROR: checkpoint not found at ${LOAD_PATH}" >&2
  exit 1
fi

echo "=== extending P13 OWT training on 2 GPUs to 200k steps from ${LOAD_PATH} at $(date) ==="

composer -n 2 scripts/composer_scripts/train_discrete_denoiser.py \
  run_name=${RUN_NAME} \
  seed=1234 \
  pretrained_model_name_or_path=null \
  tokenizer=autotokenizer \
  tokenizer.pretrained_model_name_or_path=gpt2 \
  collator=blockflow \
  collator@eval_collator=blockflow \
  dataset@train_dataset=owt_train_setflow_packed_gpt2 \
  dataset@eval_dataset=owt_eval_setflow_packed_gpt2 \
  train_dataset.dataset_path=/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_train_bs1024_packed_setflow_gpt2.dat \
  eval_dataset.dataset_path=/scratch/khiem.tran@ad.wsu.edu/mdlm/data_cache/owt_valid_bs1024_packed_setflow_gpt2.dat \
  model=setflow \
  model.config.length=1024 \
  model.config.ordering_horizon=1024 \
  model.config.desired_window=4 \
  model.config.max_window=8 \
  model.config.order_grid_steps=128 \
  model.config.num_flow_steps=16 \
  model.config.attn_backend=sdpa \
  model/backbone@model.config.backbone_config=dit_continuous \
  model.config.backbone_config.hidden_size=768 \
  model.config.backbone_config.num_layers=9 \
  model.config.backbone_config.n_heads=12 \
  model.config.backbone_config.vocab_size=50258 \
  model.config.backbone_config.attn_backend=sdpa \
  model.config.backbone_config.pretrained_embedding_model=null \
  model.config.backbone_config.continuous_embedding_type=shared_linear \
  training.compile_backbone=false \
  training.antithetic_sampling=false \
  training.global_batch_size=512 \
  training.grad_accum=8 \
  training.autoresume=false \
  training.load_path=${LOAD_PATH} \
  eval_dataloader.batch_size=32 \
  block_size=1024 \
  eval_block_size=1024 \
  window_size=null \
  composer.optimizer.lr=3e-4 \
  composer/lr_scheduler=cosine_annealing_with_warmup \
  composer.lr_scheduler.t_warmup=2500ba \
  composer.lr_scheduler.t_max=200000ba \
  composer.lr_scheduler.alpha_f=0.0 \
  composer.trainer.max_duration=200000ba \
  composer.trainer.save_interval=4000ba \
  composer.trainer.eval_interval=4000ba \
  composer.trainer.save_num_checkpoints_to_keep=-1 \
  composer/callbacks=[hf_compatible_checkpointing,lr_monitor,runtime_estimator,save_best_checkpointing,speed_monitor] \
  composer.callbacks.hf_compatible_checkpointing.disable_hf=true \
  composer.loggers=null \
  train_dataloader.num_workers=4 \
  hydra.run.dir=${RUN_DIR}/${RUN_NAME}

echo "=== training process exited at $(date) ==="
