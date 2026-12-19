# AI-only materials generation and review

November 6, 2026. The user selected **AI-only review, explicitly disclosed**.
This supplements PROTOCOL.md before collection of target-model intervention
forecasts. No independent human validation is claimed.

`materials.py` consumes only the hash-verified, outcome-blinded 318-row export
in `artifacts/preparation_20261106/generation_inputs.jsonl`. It reads no outcome,
reference-answer, future-price, training-result, or target-model-output file.
It reconstructs requests from a whitelist rather than forwarding arbitrary rows.
No browsing or model tools are enabled. The API model, endpoint, prompts, code,
protocol, input hash, output-token limit, and revision cap are recorded before
any request. Provider-returned model IDs, response IDs, and token usage are saved.
Generator and reviewer can still have pretrained knowledge; input blinding is
not a guarantee of absence of memorized outcomes.

For every market, the generator writes independent supportive, opposing, and
orthogonal hypothetical reports plus private rationales. The review is a separate
stateless call: the reviewer receives the original historical context and three
reports in a reproducible shuffled order labeled A/B/C. It receives neither
intended branch labels nor generator rationales. It assigns directions itself
and assesses novelty, non-resolution, cutoff consistency, unchanged criteria,
absence of update instructions, naturalistic content, absence of false claims of
real-source verification, and comparability of the directional pair.

The same configured API model performs generation and review in separate calls.
This is AI screening, not independent-model or human validation. Shared model
biases and subtle directional ambiguity remain limitations. Review directions
must match all three intended directions; every quality flag must pass; there
must be no unresolved issues. A generator ambiguity flag also blocks acceptance.

At most three candidate/review rounds per market are allowed (at most 1,908 calls
for all 318 markets). Revisions use only material-review feedback. All candidates,
requests, responses, label mappings, issues, and accepted packets are retained.
First fully passing candidate is accepted. There is no selection based on the
models under test, historical outcomes, or observed updating effects. Exhausted
or failed cases remain explicitly unresolved; no market is dropped. Further
revision requires a documented amendment and preserved lineage.

Requests are reserved before dispatch. An interrupted request without a recorded
response is treated as uncertain and is not silently resubmitted. Authentication,
missing-model, and rate-limit errors stop new API dispatch. Transport and response
errors remain in the record. This is a call/token bound, not a monetary budget;
provider pricing and any applicable spending limit must be checked separately.

`reviewed_packets.jsonl` is produced only after all 318 markets pass. The existing
compiler additionally requires the complete verified replication checkpoint
roster. No target-model inference is launched by this materials workflow.

Offline preparation (replace MODEL/BASE_URL with the working deployment):

```bash
python exp3_training_transfer/polymarket/fixed_history/materials.py \
  --out /absolute/path/to/new_materials_campaign \
  --base-url BASE_URL --model MODEL --dry-run
```

To execute, omit `--dry-run` and provide `--key-file /path/to/credential` or set
`FIXED_HISTORY_API_KEY`. Use `--auth-header Authorization` for bearer-token API
keys, or the default `api-key` header for Azure. No credential is written to the
campaign or supplied as a command-line value. Set `--reasoning-effort` only when
supported by the chosen deployment. A small `--limit 3` campaign can verify the
connection and output format; its reports remain a separate preserved pilot.

The runner uses the Responses API's strict JSON-schema format, following
[official Structured Outputs documentation](https://developers.openai.com/api/docs/guides/structured-outputs).
Schema compliance alone is not evidence of scientific validity.

## Requested deployment and Entra ID

The user specified `gpt-5.4` at
`https://liv-forecast.services.ai.azure.com/openai/v1` with Entra ID.
The runner supports `--entra-id`: `DefaultAzureCredential` obtains tokens for
`https://ai.azure.com/.default`, with refresh before each API dispatch. Tokens
are never written into campaign artifacts. An initial credential check occurs
before any model request; refresh failure stops further dispatch.

```bash
.runtime/fixed_history_api/bin/python \
  exp3_training_transfer/polymarket/fixed_history/materials.py \
  --out exp3_training_transfer/polymarket/fixed_history/artifacts/gpt54_entra_pilot \
  --base-url https://liv-forecast.services.ai.azure.com/openai/v1 \
  --model gpt-5.4 --entra-id --reasoning-effort medium --limit 3 --workers 1
```

Append `--check-auth` to test credential availability without sending a model
request. Append `--dry-run` instead for a fully offline check. A successful token
lookup alone does not establish access to the Azure model deployment. The SDK
requires an authenticated identity in this execution environment; the endpoint
and client example alone do not supply one.


## Material-only pilot amendment before the full batch

The authenticated three-market pilot used gpt-5.4. Inspection of its candidate
texts found two subtle issues not fully captured by the initial checks: controls
sometimes explicitly stated that they did not affect the event, and directional
reports sometimes appended an interpretation of what the evidence implied.
The full-batch prompts now prohibit both, with separate reviewer flags
`no_irrelevance_cue` and `no_directional_commentary`. The hypothetical framing
is supplied by the common experimental wrapper, so reports use direct factual
wording rather than repeated "Hypothetically" prefixes. This amendment is based
only on material text and material reviews, before target-model intervention
inference. Original pilot sources, candidates, and reviews remain preserved;
they will not enter the full-batch packet set. Full runs snapshot their source.
