from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

from nemo_inference_telemetry.costs import (
    CostAggregationError,
    PricingRecord,
    TelemetryAggregate,
    TokenUsage,
    _telemetry_model_key,
    _tokens_from_record,
    fetch_models_dev_payload,
    load_models_dev_pricing,
    price_aggregates,
)

_SCHEMA_VERSION = "agent-eval-cost-latency-summary:v1"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise CostAggregationError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise CostAggregationError(f"JSONL record at {path}:{line_number} must be an object")
            rows.append(value)
    return rows


def summarize_eval_run(
    *,
    query_metrics: Sequence[dict[str, Any]],
    telemetry_records: Sequence[dict[str, Any]],
    pricing_records: Sequence[PricingRecord],
    provider: str | None = None,
    model: str | None = None,
    non_interactive: bool = False,
    tolerance_seconds: float = 2.0,
) -> dict[str, Any]:
    telemetry = [record for record in telemetry_records if _record_time(record) is not None]
    priced_events = _price_events(
        telemetry,
        pricing_records,
        provider=provider,
        model=model,
        non_interactive=non_interactive,
    )
    assignments = _assign_telemetry_to_queries(query_metrics, telemetry, tolerance_seconds=tolerance_seconds)

    rows: list[dict[str, Any]] = []
    total_tokens = TokenUsage()
    total_cost_usd = 0.0
    total_calls = 0
    assigned_indices: set[int] = set()

    for query_index, query_metric in enumerate(query_metrics):
        event_indices = assignments.get(query_index, [])
        assigned_indices.update(event_indices)
        slot_counts: Counter[str] = Counter()
        slot_latency_seconds: dict[str, float] = defaultdict(float)
        query_tokens = TokenUsage()
        query_cost = 0.0
        for event_index in event_indices:
            record = telemetry[event_index]
            priced = priced_events[event_index]
            virtual_model = str(record.get("virtual_model") or "unknown")
            slot_counts[virtual_model] += 1
            latency_seconds = _as_float(record.get("latency_seconds")) or 0.0
            slot_latency_seconds[virtual_model] += latency_seconds
            query_tokens = query_tokens + _tokens_from_record(record)
            query_cost += priced["cost_usd"]

        total_tokens = total_tokens + query_tokens
        total_cost_usd += query_cost
        total_calls += len(event_indices)
        rows.append(
            {
                "dataset_index": query_metric.get("dataset_index"),
                "category_index": query_metric.get("category_index"),
                "category": query_metric.get("category"),
                "query": query_metric.get("query"),
                "status": query_metric.get("status"),
                "scored": query_metric.get("scored"),
                "passed": query_metric.get("passed"),
                "agent_e2e_seconds": _first_number(
                    query_metric.get("agent_reported_seconds"),
                    query_metric.get("agent_wall_seconds"),
                ),
                "agent_wall_seconds": query_metric.get("agent_wall_seconds"),
                "agent_reported_seconds": query_metric.get("agent_reported_seconds"),
                "eval_row_seconds": query_metric.get("eval_row_seconds"),
                "inference_call_count": len(event_indices),
                "slots": dict(sorted(slot_counts.items())),
                "slot_latency_seconds": {k: round(v, 6) for k, v in sorted(slot_latency_seconds.items())},
                "llm_latency_seconds_sum": round(sum(slot_latency_seconds.values()), 6),
                "tokens": _tokens_dict(query_tokens),
                "estimated_cost_usd": round(query_cost, 9),
            }
        )

    unmatched_indices = sorted(set(range(len(telemetry))) - assigned_indices)
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "source": "agent-eval-query-metrics + nemo-inference-telemetry-jsonl",
        "assignment": {
            "method": "telemetry request_start_timestamp within query_start/query_end window",
            "tolerance_seconds": tolerance_seconds,
            "unmatched_telemetry_events": len(unmatched_indices),
        },
        "totals": {
            "queries": len(rows),
            "inference_calls": total_calls,
            "tokens": _tokens_dict(total_tokens),
            "estimated_cost_usd": round(total_cost_usd, 9),
            "agent_e2e_seconds_sum": round(sum(_as_float(row.get("agent_e2e_seconds")) or 0.0 for row in rows), 6),
            "eval_row_seconds_sum": round(sum(_as_float(row.get("eval_row_seconds")) or 0.0 for row in rows), 6),
            "llm_latency_seconds_sum": round(sum(_as_float(row.get("llm_latency_seconds_sum")) or 0.0 for row in rows), 6),
        },
        "rows": rows,
    }
    if unmatched_indices:
        payload["unmatched_telemetry"] = [
            {
                "timestamp": telemetry[index].get("timestamp"),
                "request_start_timestamp": telemetry[index].get("request_start_timestamp"),
                "virtual_model": telemetry[index].get("virtual_model"),
                "proxied_model": telemetry[index].get("proxied_model"),
            }
            for index in unmatched_indices[:50]
        ]
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Join agent eval query latency with NeMo inference telemetry cost.")
    parser.add_argument("query_metrics_jsonl", type=Path, help="JSONL emitted via AGENT_EVAL_QUERY_METRICS_JSONL.")
    parser.add_argument("telemetry_jsonl", type=Path, help="JSONL emitted by nemo-inference-telemetry.")
    parser.add_argument("--pricing-json", type=Path, help="Pinned models.dev api.json snapshot. Defaults to live fetch.")
    parser.add_argument("--provider", help="Provider id to use or prefer, for example nvidia or openai.")
    parser.add_argument("--model", help="Pricing model id override when telemetry model ids do not match models.dev.")
    parser.add_argument("--pricing-date", help="Date label for a supplied pricing snapshot. Defaults to today.")
    parser.add_argument("--non-interactive", action="store_true", help="Fail instead of asking provider/model selection questions.")
    parser.add_argument("--tolerance-seconds", type=float, default=2.0)
    parser.add_argument("--format", choices=("terminal", "json"), default="terminal")
    parser.add_argument("--output", type=Path, help="Optional output file. Terminal summaries still print to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        query_metrics = load_jsonl(args.query_metrics_jsonl)
        telemetry_records = load_jsonl(args.telemetry_jsonl)
        if args.pricing_json is not None:
            payload_text = args.pricing_json.read_text(encoding="utf-8")
            source_url = str(args.pricing_json)
        else:
            payload_text = fetch_models_dev_payload()
            source_url = "https://models.dev/api.json"
        pricing_records = load_models_dev_pricing(
            payload_text,
            pricing_date=args.pricing_date,
            source_url=source_url,
            provider_filter=args.provider,
            model_filter=args.model,
        )
        summary = summarize_eval_run(
            query_metrics=query_metrics,
            telemetry_records=telemetry_records,
            pricing_records=pricing_records,
            provider=args.provider,
            model=args.model,
            non_interactive=args.non_interactive,
            tolerance_seconds=args.tolerance_seconds,
        )
    except (OSError, CostAggregationError) as exc:
        parser.exit(2, f"error: {exc}\n")

    output = json.dumps(summary, indent=2, sort_keys=True) if args.format == "json" else render_terminal(summary)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)
    return 0


def render_terminal(summary: dict[str, Any]) -> str:
    totals = summary["totals"]
    lines = [
        "Agent eval cost and latency summary",
        "",
        f"queries: {totals['queries']}",
        f"inference_calls: {totals['inference_calls']}",
        f"tokens: input={totals['tokens']['input_tokens']} output={totals['tokens']['output_tokens']} total={totals['tokens']['total_tokens']}",
        f"estimated_cost: ${totals['estimated_cost_usd']:.6f}",
        f"agent_e2e_seconds_sum: {totals['agent_e2e_seconds_sum']:.3f}",
        f"eval_row_seconds_sum: {totals['eval_row_seconds_sum']:.3f}",
        f"llm_latency_seconds_sum: {totals['llm_latency_seconds_sum']:.3f}",
        f"unmatched_telemetry_events: {summary['assignment']['unmatched_telemetry_events']}",
        "",
        "Rows:",
    ]
    for row in summary["rows"]:
        lines.append(
            "  [{idx}] {category} {status} agent={agent}s eval={eval}s calls={calls} cost=${cost:.6f} query={query}".format(
                idx=row.get("dataset_index"),
                category=row.get("category"),
                status=row.get("status"),
                agent=row.get("agent_e2e_seconds"),
                eval=row.get("eval_row_seconds"),
                calls=row.get("inference_call_count"),
                cost=row.get("estimated_cost_usd") or 0.0,
                query=str(row.get("query") or "")[:120],
            )
        )
    return "\n".join(lines)


def _price_events(
    telemetry_records: Sequence[dict[str, Any]],
    pricing_records: Sequence[PricingRecord],
    *,
    provider: str | None,
    model: str | None,
    non_interactive: bool,
) -> list[dict[str, Any]]:
    aggregates = [
        TelemetryAggregate(
            model_key=_telemetry_model_key(record),
            virtual_model=_optional_str(record.get("virtual_model")),
            run_id=_optional_str(record.get("run_id")),
            event_count=1,
            first_seen=_optional_str(record.get("timestamp")),
            last_seen=_optional_str(record.get("timestamp")),
            tokens=_tokens_from_record(record),
        )
        for record in telemetry_records
    ]
    priced = price_aggregates(
        aggregates,
        pricing_records,
        provider=provider,
        model=model,
        non_interactive=non_interactive,
    )
    return [
        {
            "cost_usd": item.costs.total_cost_usd,
            "pricing_provider": None if item.pricing is None else item.pricing.provider,
            "pricing_model": None if item.pricing is None else item.pricing.model,
        }
        for item in priced
    ]


def _assign_telemetry_to_queries(
    query_metrics: Sequence[dict[str, Any]],
    telemetry_records: Sequence[dict[str, Any]],
    *,
    tolerance_seconds: float,
) -> dict[int, list[int]]:
    windows: list[tuple[int, datetime, datetime, str | None]] = []
    tolerance = timedelta(seconds=max(tolerance_seconds, 0.0))
    for index, metric in enumerate(query_metrics):
        start = _parse_timestamp(metric.get("query_start_timestamp"))
        end = _parse_timestamp(metric.get("query_end_timestamp"))
        if start is None or end is None:
            continue
        windows.append((index, start, end + tolerance, _optional_str(metric.get("run_id"))))

    assignments: dict[int, list[int]] = defaultdict(list)
    for event_index, record in enumerate(telemetry_records):
        event_time = _record_time(record)
        if event_time is None:
            continue
        event_run_id = _optional_str(record.get("run_id"))
        for query_index, start, end, query_run_id in windows:
            if query_run_id and event_run_id and query_run_id != event_run_id:
                continue
            if start <= event_time <= end:
                assignments[query_index].append(event_index)
                break
    return assignments


def _record_time(record: dict[str, Any]) -> datetime | None:
    return _parse_timestamp(record.get("request_start_timestamp")) or _parse_timestamp(record.get("timestamp"))


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _tokens_dict(tokens: TokenUsage) -> dict[str, int]:
    return {
        "input_tokens": tokens.input_tokens,
        "cache_creation_input_tokens": tokens.cache_creation_input_tokens,
        "cached_input_tokens": tokens.cached_input_tokens,
        "output_tokens": tokens.output_tokens,
        "reasoning_output_tokens": tokens.reasoning_output_tokens,
        "total_tokens": tokens.total_tokens,
    }


def _first_number(*values: Any) -> float | None:
    for value in values:
        number = _as_float(value)
        if number is not None:
            return number
    return None


def _as_float(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


if __name__ == "__main__":
    raise SystemExit(main())
