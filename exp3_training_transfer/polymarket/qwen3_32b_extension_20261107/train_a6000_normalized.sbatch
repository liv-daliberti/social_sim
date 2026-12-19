#!/bin/bash
#SBATCH --partition=all
#SBATCH --account=mltheory
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:a6000:4
#SBATCH --mem=220G
#SBATCH --time=3-00:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
CAMPAIGN="$REPO/exp3_training_transfer/polymarket/qwen3_32b_extension_20261107"
POLY="$REPO/exp3_training_transfer/polymarket"
DATA="$POLY/data/exp3b_registered"
source "$REPO/.runtime/oat_env.sh"
# Keep Ray UNIX socket names below Linux's 107-byte limit.
export TMPDIR="$(mktemp -d /tmp/q32.XXXXXXXX)"
export RAY_TMPDIR="$TMPDIR"
PY="$REPO/.runtime/oat_conda/bin/python"
export PYTHONPATH="$REPO/exp3_training_transfer/mechanism_family:$REPO/exp3_training_transfer/biased_news${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
: "${MODEL_KEY:?}"
: "${SEED:?}"
: "${STAGE:?}"
[ "$MODEL_KEY" = qwen3_32b ] || { echo 'Unexpected model key'; exit 2; }

"$PY" "$CAMPAIGN/extension.py" validate
"$PY" - "$CAMPAIGN" <<'CHECK_AMENDMENT'
import hashlib,json,sys
from pathlib import Path
h=Path(sys.argv[1]);a=json.loads((h/'adapter_format_amendment.json').read_text())
for name,digest in a['files_sha256'].items():
    if hashlib.sha256((h/name).read_bytes()).hexdigest()!=digest:
        raise SystemExit('A6000 amendment source changed: '+name)
CHECK_AMENDMENT
MODEL_KEY=qwen3_32b
MODEL="$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["snapshot"])' "$CAMPAIGN/base_manifest.json")"
TRAINER="$REPO/exp3_training_transfer/mechanism_family/run_mechanism_rl.py"
TEMPLATE=auto_no_think; GPUS=4; VLLM_RATIO=0.78
case "$SEED" in 42|43|44) ;; *) exit 2 ;; esac
case "$STAGE" in
 canary) MAX_TRAIN=32; EVAL_STEPS=2; SAVE_STEPS=2 ;;
 full) MAX_TRAIN=4800; EVAL_STEPS=25; SAVE_STEPS=50 ;;
 *) exit 2 ;;
esac
OUT="$CAMPAIGN/reports/${STAGE}_${MODEL_KEY}_seed${SEED}_j${SLURM_JOB_ID}"
mkdir -p "$OUT"
cp "$CAMPAIGN/base_manifest.json" "$OUT/base_manifest.json"
cp "$DATA/manifest.json" "$OUT/dataset_manifest.json"
cp "$CAMPAIGN/PROTOCOL.md" "$OUT/PROTOCOL.md"
cp "$CAMPAIGN/train_a6000_normalized.sbatch" "$OUT/train.sbatch"
cp "$CAMPAIGN/a6000_amendment.json" "$OUT/a6000_amendment.json"
cp "$CAMPAIGN/ray_tmp_amendment.json" "$OUT/ray_tmp_amendment.json"
cp "$CAMPAIGN/adapter_format_amendment.json" "$OUT/adapter_format_amendment.json"
cp "$TRAINER" "$OUT/trainer_source.py"

"$PY" "$CAMPAIGN/verify_inputs.py" --model-key "$MODEL_KEY" --out "$OUT/preflight.json"
cd "$REPO/.runtime/oat"
"$PY" "$TRAINER" \
 --critic_type drgrpo --gpus "$GPUS" --num_gpus_per_actor 2 \
 --lora_rank 32 --lora_alpha 64 --vllm_gpu_ratio "$VLLM_RATIO" \
 --max_model_len 1920 --enable_prefix_caching --gradient-checkpointing --gradient-checkpointing-use-reentrant \
 --flash-attn --bf16 --zero-stage 3 --no-use_fused_lm_head --lora_sync_only --ref_offload --beta 0 --enforce_eager --disable_custom_all_reduce \
 --learning_rate 0.000001 --lr_scheduler constant --lr_warmup_ratio 0.03 \
 --num_ppo_epochs 1 --seed "$SEED" --oracle_type reward --oracle math \
 --pretrain "$MODEL" --prompt_template "$TEMPLATE" \
 --prompt_data "$DATA/hf_train_schedule" --eval_data "$DATA/hf_dev" \
 --train_split train --input_key input --output_key reference --eval_input_key input \
 --max-train "$MAX_TRAIN" --num_prompt_epoch 1 --prompt_max_length 1792 \
 --num_samples 8 --temperature 1.3 --top_p 1 --generate_max_length 128 \
 --train_batch_size 16 --train_batch_size_per_device 1 \
 --rollout_batch_size 16 --rollout_batch_size_per_device 8 --pi_buffer_maxlen_per_device 64 \
 --eval_batch_size 128 --eval_steps "$EVAL_STEPS" --eval_temperature 0 --eval_n 1 \
 --eval_generate_max_length 128 --save_steps "$SAVE_STEPS" --max_save_num 3 \
 --save_path "$OUT" --no-use-wb 2>&1 | tee "$OUT/train.log"

"$PY" "$CAMPAIGN/normalize_adapter.py" --root "$OUT" --presentations "$MAX_TRAIN"
"$PY" "$CAMPAIGN/verify_training.py" --root "$OUT" --presentations "$MAX_TRAIN"
