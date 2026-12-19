# 14B factual-news pilot extension

Requested after viewing the 4B/8B pilot. Evaluate Qwen3-14B base and seed-42 round-50 on the exact same nine markets, three news packets, paired prompts, labels, decoding and scoring. This is a follow-up diagnostic, not an independent confirmation. No outcome-based task edits. Two A5000 GPUs use tensor parallelism, matching existing 14B inference. 180 responses total.

The parent protocol and limitations apply: three shared news events, one training seed, retrospectively retrieved official editions, no population inference. Value of news = Brier without news minus Brier with news; report base/trained absolute values and their difference. The input files have identical hashes to the parent pilot. Existing 4B/8B results remain frozen.

See manifest.json for the parent manifest hash, base/adapter hashes and completion record; RESULTS.md and analysis.json will contain the results.
