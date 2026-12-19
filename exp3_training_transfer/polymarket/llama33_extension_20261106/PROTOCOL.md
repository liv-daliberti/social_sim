# Llama 3.3 70B extension, November 6, 2026

The user selected meta-llama/Llama-3.3-70B-Instruct after observing reduced news
responsiveness in Llama 3.1 8B seed 42. This is an exploratory extension selected
after inspecting earlier results, not a replacement or a preregistered fourth
model. Size and model version both change; differences cannot identify either
factor alone. All original runs and findings remain part of the study.

Pin upstream revision 6f6073b423013f6a7d4d9f39144961bfbfbc386b. Hash all downloaded
weights and configuration files. Use the unchanged registered 4,800-presentation
schedule and 512-market development set, seeds 42/43/44, Brier reward, rank32 /
alpha64 LoRA, learning rate 1e-6, batch16, eight rollouts, rollout temperature1.3,
300 rounds, and the model's auto chat template. Do not change the reward or select
checkpoints based on the evidence-updating results. Final step301 is the endpoint.

Eight A100 80GB GPUs support four tensor-parallel actor GPUs and four ZeRO-3
learner GPUs. Each learner receives four prompts and retains32 rollout samples,
preserving global batch16/eight samples per prompt. Adapter-only synchronization,
eager execution, and disabled custom all-reduce are infrastructure settings.
The two-round canary tests loading, generation, optimization and saving only;
full runs depend on its success, never on predictive improvement. Full seeds
run serially as resources become available without cancelling existing jobs.

Evaluate base and each completed seed on the existing, immutable 316-market,
948-report release, using the exact 1,580 prompts and original five-draw sampling.
Inference uses eight A5000 GPUs with bfloat16, tensor parallelism8, context4096,
batch8 and max32 active sequences; no quantization. Each unit collects7,900 draws,
for31,600 total. Record hardware/software and retain invalid responses. Never
replace a complete unit. Interrupted unsaved batches require explicit documented
recovery. The parent code is reused as a separate file; its frozen files and
three-model roster are unchanged.

All three seeds remain required for the final extension comparison. Use the
existing market-family bootstrap and mean of per-seed outcomes. The original
three-family adjustment can be shown for reference, but does not make this
post-result extension confirmatory. Report control sensitivity and update-size
thresholds alongside any-direction success. Historical endpoint and scale
forecasting comparisons are separate from hypothetical evidence updating.
