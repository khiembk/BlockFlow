#!/usr/bin/env bash
# Fresh conditional SetFlow run. Never resume an AdaptiveBlockFlow checkpoint here.
set -e
cd "${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
source ./setup_env.sh
set -uo pipefail
devices="${NUM_VISIBLE_DEVICES:-$(nvidia-smi -L | wc -l)}"
batch="${BATCH_SIZE:-256}"
micro="${MICRO_BATCH_SIZE:-8}"
if (( devices != 2 || batch < 1 || micro < 1 || batch % (devices * micro) != 0 )); then
    echo 'Require two GPUs and BATCH_SIZE divisible by NUM_VISIBLE_DEVICES * MICRO_BATCH_SIZE' >&2
    exit 1
fi
seed="${SEED:-1234}"
name="${RUN_NAME:-wmt_p1_gpt2_seed${seed}_$(date +%Y%m%d_%H%M%S)}"
duration="${MAX_DURATION:-120000ba}"
out="${RUN_DIR:-/scratch/${USER:-$(id -un)}/blockflow_outputs}/$name"
if [[ -e "$out" ]]; then echo "Use a fresh run directory: $out" >&2; exit 1; fi
python - <<'CHECK'
import torch
from scripts.utils import maybe_add_missing_special_tokens
from transformers import AutoTokenizer
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(names) != 2 or not all("A40" in n for n in names):
    raise SystemExit(f"Expected exactly two assigned A40s, found {names}")
tok = maybe_add_missing_special_tokens(AutoTokenizer.from_pretrained("gpt2"))
print(names, len(tok), tok.special_tokens_map)
if len(tok) != 50258 or tok.eos_token_id != 50256:
    raise SystemExit("Check P13 tokenizer registration before training")
CHECK
composer -n "$devices" scripts/composer_scripts/train_discrete_denoiser.py \
  run_name="$name" seed="$seed" hydra.run.dir="$out" pretrained_model_name_or_path=null training.autoresume=false training.load_path=null \
  tokenizer=autotokenizer tokenizer.pretrained_model_name_or_path=gpt2 \
  collator=blockflow collator@eval_collator=blockflow \
  dataset@train_dataset=wmt14_train dataset@eval_dataset=wmt14_eval \
  model=conditional_setflow model/backbone@model.config.backbone_config=dit_continuous \
  model.config.backbone_config.hidden_size=768 model.config.backbone_config.n_heads=12 \
  model.config.backbone_config.num_layers=9 model.config.backbone_config.vocab_size=50258 \
  model.config.backbone_config.pretrained_embedding_model=null \
  model.config.backbone_config.freeze_pretrained_embeddings=false \
  model.config.backbone_config.continuous_embedding_type=shared_linear \
  block_size=192 eval_block_size=192 window_size=null \
  training.global_batch_size="$batch" training.grad_accum=$((batch / (devices * micro))) \
  training.antithetic_sampling=false eval_dataloader.batch_size="$micro" \
  train_dataloader.num_workers="${NUM_WORKERS:-4}" \
  composer.optimizer.lr=3e-4 composer/lr_scheduler=cosine_annealing_with_warmup composer.lr_scheduler.t_max="$duration" composer.lr_scheduler.alpha_f=0.0 composer.lr_scheduler.t_warmup="${WARMUP_DURATION:-2500ba}" \
  composer.trainer.max_duration="$duration" composer.trainer.save_interval=2000ba \
  composer.trainer.eval_interval=2000ba composer.trainer.save_num_checkpoints_to_keep=3 \
  composer/callbacks=[hf_compatible_checkpointing,lr_monitor,runtime_estimator,save_best_checkpointing,speed_monitor,bleu_eval] \
  composer.callbacks.hf_compatible_checkpointing.disable_hf=true \
  composer.callbacks.bleu_eval.max_new_tokens=96 \
  composer.callbacks.bleu_eval.num_samples="${BLEU_NUM_SAMPLES:-20}" \
  composer.callbacks.bleu_eval.eval_interval="${BLEU_EVAL_INTERVAL:-2000}" \
  composer.loggers=null "$@"
