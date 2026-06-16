# NeMo Inference Telemetry

`nemo-inference-telemetry` is an Inference Gateway middleware plugin that records
per-request token usage for VirtualModel traffic. When attached in both the
request and post-response phases it also records per-LLM-call latency.

Attach it only as `post_response_middleware` when you want token telemetry
without adding file I/O to the response path. Attach the same config to both
`request_middleware` and `post_response_middleware` when you also need latency:
the request hook stores the start time in request-local middleware state, and
the post-response hook writes usage plus elapsed time after the response is
built.

Example VirtualModel middleware entry:

```json
{
  "name": "nemo-inference-telemetry",
  "config_type": "telemetry_config",
  "config": {
    "output_path": "/tmp/agent-eval-usage.jsonl",
    "run_id": "agent-eval-cost-example"
  }
}
```

For token and latency runs, place that entry in both phases:

```json
{
  "request_middleware": [{ "name": "nemo-inference-telemetry", "config_type": "telemetry_config", "config": { "output_path": "/tmp/agent-eval-usage.jsonl" } }],
  "post_response_middleware": [{ "name": "nemo-inference-telemetry", "config_type": "telemetry_config", "config": { "output_path": "/tmp/agent-eval-usage.jsonl" } }]
}
```

Each JSONL record includes the request id, workspace, VirtualModel slot, proxied
backend model, response model, captured run id, token usage fields from the
provider response, and latency fields. `latency_ms`/`latency_seconds` are `null`
when the middleware did not run in the request phase.

## Cost Accounting

The middleware records usage only. Price lookup and cost aggregation are handled
outside the inference request path so eval runs stay reproducible and do not
depend on a live pricing registry.

Use `nemo-inference-telemetry-cost` to read the JSONL records and apply a
models.dev-style pricing snapshot. If more than one provider row matches a
telemetry model, the command asks which provider/model row to use instead of
guessing.

```bash
nemo-inference-telemetry-cost /tmp/agent-eval-usage.jsonl \
  --pricing-json /tmp/models-dev-api-2026-06-14.json \
  --provider nvidia
```

The middleware normalizes OpenAI-compatible usage fields. `input_tokens`
includes the `cached_input_tokens` subset, and `output_tokens` includes the
`reasoning_output_tokens` subset. Cost aggregation therefore bills uncached
input as `input_tokens - cached_input_tokens`, bills cached input once at the
`cache_read` rate, and bills `output_tokens` once at the output rate. Provider
selection chooses the pinned price card; it does not change token semantics.

## Eval Query Summary

For agent evals, set `AGENT_EVAL_QUERY_METRICS_JSONL` so the eval harness
writes one query-level timing record per attempted query. Then join that file
with IGW telemetry to get per-query latency, slot calls, tokens, and dollars:

```bash
nemo-inference-telemetry-eval-summary /tmp/agent-eval-query-metrics.jsonl /tmp/agent-eval-usage.jsonl \
  --pricing-json /tmp/models-dev-api-2026-06-14.json \
  --provider nvidia \
  --output /tmp/agent-eval-cost-latency-summary.json
```

The summary assigns telemetry events to query rows by matching each telemetry
`request_start_timestamp` to the eval row's `query_start_timestamp` /
`query_end_timestamp` window. `agent_e2e_seconds` is the NAT/backend answer
latency reported by the eval adapter when available; `eval_row_seconds` includes
the rest of the evaluator work such as SQL checks and judge calls.
