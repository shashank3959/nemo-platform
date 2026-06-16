from __future__ import annotations

from nemo_inference_telemetry.costs import PricingRecord
from nemo_inference_telemetry.eval_summary import summarize_eval_run


def test_summarize_eval_run_assigns_tokens_cost_and_latency_by_query():
    query_metrics = [
        {
            "run_id": "run-1",
            "dataset_index": 0,
            "category_index": 0,
            "category": "list",
            "query": "list bugs",
            "status": "passed",
            "scored": True,
            "passed": True,
            "query_start_timestamp": "2026-06-14T10:00:00+00:00",
            "query_end_timestamp": "2026-06-14T10:00:10+00:00",
            "agent_reported_seconds": 9.5,
            "agent_wall_seconds": 9.7,
            "eval_row_seconds": 11.0,
        }
    ]
    telemetry_records = [
        {
            "timestamp": "2026-06-14T10:00:02+00:00",
            "request_start_timestamp": "2026-06-14T10:00:01+00:00",
            "run_id": "run-1",
            "virtual_model": "sample-planner",
            "proxied_model": "nvidia/nemotron-3-ultra-550b-a55b",
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
            "latency_seconds": 1.2,
        },
        {
            "timestamp": "2026-06-14T10:00:07+00:00",
            "request_start_timestamp": "2026-06-14T10:00:06+00:00",
            "run_id": "run-1",
            "virtual_model": "sample-text2sql",
            "proxied_model": "nvidia/nemotron-3-ultra-550b-a55b",
            "input_tokens": 2000,
            "output_tokens": 200,
            "total_tokens": 2200,
            "latency_seconds": 2.3,
        },
    ]
    pricing = [
        PricingRecord(
            provider="nvidia",
            provider_name="NVIDIA",
            model="nvidia/nemotron-3-ultra-550b-a55b",
            model_name="Ultra",
            input_cost_per_million=0.5,
            output_cost_per_million=2.5,
            cache_read_cost_per_million=0.15,
            cache_write_cost_per_million=None,
            source_url="test",
            pricing_date="2026-06-14",
        )
    ]

    summary = summarize_eval_run(
        query_metrics=query_metrics,
        telemetry_records=telemetry_records,
        pricing_records=pricing,
        provider="nvidia",
        non_interactive=True,
    )

    assert summary["totals"]["queries"] == 1
    assert summary["totals"]["inference_calls"] == 2
    assert summary["totals"]["tokens"]["input_tokens"] == 3000
    assert summary["totals"]["tokens"]["output_tokens"] == 300
    assert summary["totals"]["estimated_cost_usd"] == 0.00225
    row = summary["rows"][0]
    assert row["agent_e2e_seconds"] == 9.5
    assert row["slots"] == {"sample-planner": 1, "sample-text2sql": 1}
    assert row["llm_latency_seconds_sum"] == 3.5
    assert row["estimated_cost_usd"] == 0.00225
