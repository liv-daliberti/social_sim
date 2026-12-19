# Qwen2.5-72B matched 50-round campaign

Replaces the cancelled separate 25-round campaign at the user's request.
Seeds42/43/44 each start from pinned base weights and train uninterrupted for
50 rounds. Evaluate checkpoints25 and50 from the same run. The faulty original
seed42 adapter is excluded and preserved in the old campaign.

The original per-learner buffer64 retained the preceding32-sample rollout,
causing392 updates rather than200 across25 rounds. This campaign uses buffer32,
so each round has only fresh samples and the50-round target is400 updates.
See buffer_bug_audit.json and PROTOCOL.md. The original completion verifier's
strict budget is retained in the matched50 verifier; it was not relaxed.

Training uses8A100 GPUs on node302, seeds sequentially. Inference uses8A5000s
on node105 and is serialized within this campaign. There are no dependencies
on the Qwen3 matched50 campaign or the cancelled72B campaign. GPU execution
waits for pinned-file hash and tokenization preparation checks.

Read submission.json for current job IDs and results/matched_analysis.json
for the eventual within-run25-versus50 report. Original registration and
scientific sources are frozen. All base/checkpoint evaluations use the frozen
316-market evidence test plus the1024- and318-market historical tests.
