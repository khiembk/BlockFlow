#!/bin/bash
# P13 OWT resume: continues setflow_p13_owt_gpt2_1024_150m_100k_seed1234
# from the last good checkpoint (ep1-ba20000-rank0.pt) after the training
# process was killed (exit 143) at batch ~23640/100000 on 2026-12-23.
# Mirrors bash_scripts/run_train_setflow_owt.sh's exact hyperparameters
# (the ones actually used for the long successful Dec21-23 run: 2 GPUs,
# micro_batch_size=32) plus the explicit load_path override pattern
# recorded in /scratch/khiem.tran@ad.wsu.edu/logs/setflow_p13_owt_2gpu_explicit_loadpath_wrapper.log
# (training.autoresume=false + an explicit rank0 checkpoint path, since
# autoresume's own per-rank file lookup was previously found not to work).
set -e
cd /home.na1/ad.wsu.edu/khiem.tran/pvt/BlockFlow
source setup_env.sh

RUN_NAME=setflow_p13_owt_gpt2_1024_150m_100k_seed1234
RUN_DIR=/scratch/khiem.tran@ad.wsu.edu/blockflow_outputs
LOAD_PATH="${RUN_DIR}/${RUN_NAME}/checkpoints/ep1-ba20000-rank0.pt"

if [[ ! -f "${LOAD_PATH}" ]]; then
  echo "ERROR: checkpoint not found at ${LOAD_PATH}" >&2
  exit 1
fi

echo "=== resuming P13 OWT training on 2 GPUs from ${LOAD_PATH} at $(date) ==="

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
  composer.lr_scheduler.t_max=100000ba \
  composer.lr_scheduler.alpha_f=0.0 \
  composer.trainer.max_duration=100000ba \
  composer.trainer.save_interval=4000ba \
  composer.trainer.eval_interval=4000ba \
  composer.trainer.save_num_checkpoints_to_keep=-1 \
  composer/callbacks=[hf_compatible_checkpointing,lr_monitor,runtime_estimator,save_best_checkpointing,speed_monitor] \
  composer.callbacks.hf_compatible_checkpointing.disable_hf=true \
  composer.loggers=null \
  train_dataloader.num_workers=4 \
  hydra.run.dir=${RUN_DIR}/${RUN_NAME}

echo "=== training process exited at $(date) ==="
