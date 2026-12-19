# Qwen3-14B: 25-round exploratory campaign

User-selected four-size comparison: Qwen3 4B, 8B, 14B and 32B, seeds 42, 43, 44. Llama excluded.
This campaign starts each seed from the pinned original Qwen3-14B snapshot 40c069824f4251a91eefaf281ebe4c544efd3e18; no continuation from the paused long runs.
Exactly 25 rollout rounds: 400 prompt presentations, 3200 sampled responses, 200 policy SGD steps. Preserve the 4800-presentation schedule and learning-rate horizon; stop at query count 3200. Checkpoints 25 and final 26 must have identical tensors.
Same frozen train/dev/test data, DrGRPO LoRA rank32/alpha64, learning rate1e-6, batch16, eight samples, temperature1.3, max128 generated tokens. No hyperparameter selection from new evaluation outputs.
Training uses four A100 GPUs: two actor and two learner GPUs, ZeRO3, validated Ray thread-owner fix. Evaluation uses 2 RTX A5000 GPUs and the existing frozen decoding settings.
Evidence evaluation: 316 eligible markets, five branches (none/supportive/opposing/orthogonal/repeated), five draws. Primary paired success requires supportive increase AND opposing decrease relative to the same model's none branch; zero/invalid updates fail. Retain magnitude thresholds and irrelevant/repeated controls. Separate historical Brier evaluations on 1024 and 318 markets. Never score hypothetical evidence against historical outcomes.
Reuse completed 4B/8B 25-round runs. Their prompt templates differ: 4B uses biased_news, while 8B/14B/32B use auto_no_think. Training hardware topology also differs; report these limitations rather than attributing every difference solely to size.
All results are exploratory because earlier model/holdout outputs informed campaign selection. Save original outputs and source hashes.
