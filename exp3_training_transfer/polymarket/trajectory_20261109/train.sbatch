#!/bin/bash
#SBATCH --partition=mltheory
#SBATCH --account=mltheory
#SBATCH --nodelist=node302
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
set -euo pipefail
REPO=/n/fs/resemble/social_sim
CAMPAIGN="$REPO/exp3_training_transfer/polymarket/trajectory_20261109"
ORIGINAL="$REPO/exp3_training_transfer/polymarket/reproduction_20261106"
POLY="$REPO/exp3_training_transfer/polymarket"
DATA="$POLY/data/exp3b_registered"
source "$REPO/.runtime/oat_env.sh"
PY="$REPO/.runtime/oat_conda/bin/python"
export PYTHONPATH="$REPO/exp3_training_transfer/mechanism_family:$REPO/exp3_training_transfer/biased_news${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export TMPDIR="$(mktemp -d /tmp/exp4curve.${SLURM_JOB_ID}.XXXXXX)"
export RAY_TMPDIR="$TMPDIR"
: "${MODEL_KEY:?}"
: "${SEED:?}"
: "${STAGE:?}"

# Restore downloads run independently on the login host. Do not load partial files.
for attempt in $(seq 1 240); do
  [ -f "$ORIGINAL/manifests/${MODEL_KEY}_base.json" ] && break
  sleep 15
done
[ -f "$ORIGINAL/manifests/${MODEL_KEY}_base.json" ] || { echo 'Base preparation did not finish'; exit 2; }
MODEL="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot"])' "$ORIGINAL/manifests/${MODEL_KEY}_base.json")"
case "$MODEL_KEY" in
 qwen3_4b)
  TRAINER="$CAMPAIGN/${MODEL_KEY}_trainer.py"
  TEMPLATE=biased_news; GPUS=1; COLLOCATE=(--collocate); VLLM_RATIO=0.40 ;;
 qwen3_8b)
  TRAINER="$CAMPAIGN/${MODEL_KEY}_trainer.py"
  TEMPLATE=auto_no_think; GPUS=2; COLLOCATE=(); VLLM_RATIO=0.38 ;;
 llama3_1_8b)
  TRAINER="$CAMPAIGN/${MODEL_KEY}_trainer.py"
  TEMPLATE=auto; GPUS=2; COLLOCATE=(); VLLM_RATIO=0.38 ;;
 *) exit 2 ;;
esac
case "$SEED" in 42|43|44) ;; *) exit 2 ;; esac
case "$STAGE" in
 canary) MAX_TRAIN=32; EVAL_STEPS=2; SAVE_STEPS=2 ;;
 full) MAX_TRAIN=4800; EVAL_STEPS=25; SAVE_STEPS=25 ;;
 *) exit 2 ;;
esac
OUT="$CAMPAIGN/reports/${STAGE}_${MODEL_KEY}_seed${SEED}_j${SLURM_JOB_ID}"
mkdir -p "$OUT"
cp "$ORIGINAL/manifests/${MODEL_KEY}_base.json" "$OUT/base_manifest.json"
cp "$DATA/manifest.json" "$OUT/dataset_manifest.json"
cp "$CAMPAIGN/PROTOCOL.md" "$OUT/PROTOCOL.md"
cp "$CAMPAIGN/train.sbatch" "$OUT/train.sbatch"
cp "$TRAINER" "$OUT/trainer_source.py"

"$PY" "$CAMPAIGN/preflight.py"
"$PY" "$ORIGINAL/verify_inputs.py" --model-key "$MODEL_KEY" --out "$OUT/preflight.json"
cd "$REPO/.runtime/oat"
"$PY" "$TRAINER" \
 --critic_type drgrpo --gpus "$GPUS" --num_gpus_per_actor 1 "${COLLOCATE[@]}" \
 --lora_rank 32 --lora_alpha 64 --vllm_gpu_ratio "$VLLM_RATIO" \
 --max_model_len 1920 --enable_prefix_caching --gradient-checkpointing \
 --flash-attn --bf16 --zero-stage 2 --ref_offload --beta 0 \
 --learning_rate 0.000001 --lr_scheduler constant --lr_warmup_ratio 0.03 \
 --num_ppo_epochs 1 --seed "$SEED" --oracle_type reward --oracle math \
 --pretrain "$MODEL" --prompt_template "$TEMPLATE" \
 --prompt_data "$DATA/hf_train_schedule" --eval_data "$DATA/hf_dev" \
 --train_split train --input_key input --output_key reference --eval_input_key input \
 --max-train "$MAX_TRAIN" --num_prompt_epoch 1 --prompt_max_length 1792 \
 --num_samples 8 --temperature 1.3 --top_p 1 --generate_max_length 128 \
 --train_batch_size 16 --train_batch_size_per_device 1 \
 --rollout_batch_size 16 --rollout_batch_size_per_device 16 --pi_buffer_maxlen_per_device 128 \
 --eval_batch_size 128 --eval_steps "$EVAL_STEPS" --eval_temperature 0 --eval_n 1 \
 --eval_generate_max_length 128 --save_steps "$SAVE_STEPS" --max_save_num 32 \
 --save_path "$OUT" --no-use-wb 2>&1 | tee "$OUT/train.log"

"$PY" - "$OUT" "$MAX_TRAIN" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); expected=int(sys.argv[2])//16+1
paths=sorted(root.glob('debug_*/saved_models/step_*/adapter_model.safetensors'))
assert paths, 'Training did not create an adapter'
assert {int(p.parent.name.split('_')[-1]) for p in paths} >= set(range(25,301,25)) | {301}, 'Missing retained checkpoints'
final=max(paths,key=lambda p:int(p.parent.name.split('_')[-1]))
assert int(final.parent.name.split('_')[-1])==expected,(final,expected)
h=hashlib.sha256(final.read_bytes()).hexdigest()
(root/'completion.json').write_text(json.dumps({'status':'complete','final_adapter':str(final.parent),'adapter_sha256':h,'final_step':expected},indent=2)+'\n')
print('Verified final adapter:',final,h)
PY
