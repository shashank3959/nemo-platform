from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Sequence

MODELS_DEV_URL = "https://models.dev/api.json"
MAX_RESPONSE_BYTES = 10_000_000
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9._:/+-]{1,200}$")


class CostAggregationError(RuntimeError):
    """Raised when telemetry or pricing data cannot be aggregated safely."""


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_output_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens + other.cache_creation_input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_output_tokens=self.reasoning_output_tokens + other.reasoning_output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True)
class TelemetryAggregate:
    model_key: str
    virtual_model: str | None
    run_id: str | None
    event_count: int
    first_seen: str | None
    last_seen: str | None
    tokens: TokenUsage


@dataclass(frozen=True)
class PricingRecord:
    provider: str
    provider_name: str
    model: str
    model_name: str
    input_cost_per_million: float | None
    output_cost_per_million: float | None
    cache_read_cost_per_million: float | None
    cache_write_cost_per_million: float | None
    source_url: str
    pricing_date: str


@dataclass(frozen=True)
class BillableTokenCounts:
    input_tokens: int
    cache_creation_input_tokens: int
    cached_input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class CostBreakdown:
    input_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    cache_write_cost_usd: float = 0.0
    cache_read_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    priced_event_count: int = 0
    unpriced_event_count: int = 0

    def __add__(self, other: "CostBreakdown") -> "CostBreakdown":
        return CostBreakdown(
            input_cost_usd=self.input_cost_usd + other.input_cost_usd,
            output_cost_usd=self.output_cost_usd + other.output_cost_usd,
            cache_write_cost_usd=self.cache_write_cost_usd + other.cache_write_cost_usd,
            cache_read_cost_usd=self.cache_read_cost_usd + other.cache_read_cost_usd,
            total_cost_usd=self.total_cost_usd + other.total_cost_usd,
            priced_event_count=self.priced_event_count + other.priced_event_count,
            unpriced_event_count=self.unpriced_event_count + other.unpriced_event_count,
        )


@dataclass(frozen=True)
class PricedAggregate:
    aggregate: TelemetryAggregate
    pricing: PricingRecord | None
    billable_tokens: BillableTokenCounts
    costs: CostBreakdown


def load_telemetry_jsonl(path: Path) -> list[TelemetryAggregate]:
    buckets: dict[tuple[str, str | None, str | None], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise CostAggregationError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise CostAggregationError(f"Telemetry record at {path}:{line_number} must be an object")

            model_key = _telemetry_model_key(record)
            key = (model_key, _optional_str(record.get("virtual_model")), _optional_str(record.get("run_id")))
            bucket = buckets.setdefault(
                key,
                {
                    "event_count": 0,
                    "first_seen": None,
                    "last_seen": None,
                    "tokens": TokenUsage(),
                },
            )
            timestamp = _optional_str(record.get("timestamp"))
            bucket["event_count"] += 1
            bucket["tokens"] = bucket["tokens"] + _tokens_from_record(record)
            if timestamp is not None:
                first_seen = bucket["first_seen"]
                last_seen = bucket["last_seen"]
                bucket["first_seen"] = timestamp if first_seen is None else min(first_seen, timestamp)
                bucket["last_seen"] = timestamp if last_seen is None else max(last_seen, timestamp)

    return [
        TelemetryAggregate(
            model_key=model_key,
            virtual_model=virtual_model,
            run_id=run_id,
            event_count=int(bucket["event_count"]),
            first_seen=bucket["first_seen"],
            last_seen=bucket["last_seen"],
            tokens=bucket["tokens"],
        )
        for (model_key, virtual_model, run_id), bucket in sorted(buckets.items())
    ]


def load_models_dev_pricing(
    payload_text: str,
    *,
    pricing_date: str | None = None,
    source_url: str = MODELS_DEV_URL,
    provider_filter: str | None = None,
    model_filter: str | None = None,
) -> list[PricingRecord]:
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        raise CostAggregationError("Pricing payload is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise CostAggregationError("Pricing payload root must be an object")

    normalized_provider_filter = provider_filter.strip().lower() if provider_filter else None
    normalized_model_filter = _normalize_identifier(model_filter, field_name="model") if model_filter else None

    pricing_records: list[PricingRecord] = []
    for provider_key, provider_payload in sorted(payload.items()):
        if not isinstance(provider_payload, dict):
            continue
        try:
            provider = _normalize_identifier(provider_payload.get("id", provider_key), field_name="provider")
            provider_key_normalized = _normalize_identifier(provider_key, field_name="provider")
        except CostAggregationError:
            continue
        if provider != provider_key_normalized:
            continue
        if normalized_provider_filter is not None and provider.lower() != normalized_provider_filter:
            continue

        provider_name = _safe_label(provider_payload.get("name"), fallback=provider)
        models_payload = provider_payload.get("models")
        if not isinstance(models_payload, dict):
            continue
        for model_key, model_payload in sorted(models_payload.items()):
            if normalized_model_filter is not None and model_key != normalized_model_filter:
                continue
            if not isinstance(model_payload, dict):
                continue
            try:
                model = _normalize_identifier(model_payload.get("id", model_key), field_name="model")
                model_key_normalized = _normalize_identifier(model_key, field_name="model")
            except CostAggregationError:
                continue
            if model != model_key_normalized:
                continue
            if normalized_model_filter is not None and model != normalized_model_filter:
                continue

            cost_payload = model_payload.get("cost")
            if not isinstance(cost_payload, dict):
                continue
            pricing_records.append(
                PricingRecord(
                    provider=provider,
                    provider_name=provider_name,
                    model=model,
                    model_name=_safe_label(model_payload.get("name"), fallback=model),
                    input_cost_per_million=_sanitize_cost_value(cost_payload.get("input"), field_name="input"),
                    output_cost_per_million=_sanitize_cost_value(cost_payload.get("output"), field_name="output"),
                    cache_read_cost_per_million=_sanitize_cost_value(cost_payload.get("cache_read"), field_name="cache_read"),
                    cache_write_cost_per_million=_sanitize_cost_value(cost_payload.get("cache_write"), field_name="cache_write"),
                    source_url=source_url,
                    pricing_date=pricing_date or date.today().isoformat(),
                )
            )
    return pricing_records


def price_aggregates(
    aggregates: Sequence[TelemetryAggregate],
    pricing_records: Sequence[PricingRecord],
    *,
    provider: str | None = None,
    model: str | None = None,
    non_interactive: bool = False,
) -> list[PricedAggregate]:
    selected: list[PricedAggregate] = []
    choice_cache: dict[str, PricingRecord] = {}
    for aggregate in aggregates:
        pricing = _resolve_pricing(
            aggregate=aggregate,
            pricing_records=pricing_records,
            provider=provider,
            model=model,
            non_interactive=non_interactive,
            choice_cache=choice_cache,
        )
        if pricing is None:
            selected.append(
                PricedAggregate(
                    aggregate=aggregate,
                    pricing=None,
                    billable_tokens=BillableTokenCounts(0, 0, 0, 0),
                    costs=CostBreakdown(unpriced_event_count=aggregate.event_count),
                )
            )
            continue
        selected.append(
            PricedAggregate(
                aggregate=aggregate,
                pricing=pricing,
                billable_tokens=billable_token_counts(pricing.provider, aggregate.tokens),
                costs=calculate_cost_breakdown(
                    pricing=pricing,
                    tokens=aggregate.tokens,
                    event_count=aggregate.event_count,
                ),
            )
        )
    return selected


def calculate_cost_breakdown(
    *,
    pricing: PricingRecord,
    tokens: TokenUsage,
    event_count: int,
) -> CostBreakdown:
    billable_tokens = billable_token_counts(pricing.provider, tokens)
    required_rates_missing = (
        (billable_tokens.input_tokens > 0 and pricing.input_cost_per_million is None)
        or (billable_tokens.output_tokens > 0 and pricing.output_cost_per_million is None)
        or (billable_tokens.cached_input_tokens > 0 and pricing.cache_read_cost_per_million is None)
        or (billable_tokens.cache_creation_input_tokens > 0 and pricing.cache_write_cost_per_million is None)
    )
    if required_rates_missing:
        return CostBreakdown(unpriced_event_count=event_count)

    input_cost = (pricing.input_cost_per_million or 0.0) * billable_tokens.input_tokens / 1_000_000.0
    output_cost = (pricing.output_cost_per_million or 0.0) * billable_tokens.output_tokens / 1_000_000.0
    cache_write_cost = (pricing.cache_write_cost_per_million or 0.0) * billable_tokens.cache_creation_input_tokens / 1_000_000.0
    cache_read_cost = (pricing.cache_read_cost_per_million or 0.0) * billable_tokens.cached_input_tokens / 1_000_000.0
    return CostBreakdown(
        input_cost_usd=input_cost,
        output_cost_usd=output_cost,
        cache_write_cost_usd=cache_write_cost,
        cache_read_cost_usd=cache_read_cost,
        total_cost_usd=input_cost + output_cost + cache_write_cost + cache_read_cost,
        priced_event_count=event_count,
    )


def billable_token_counts(provider: str, tokens: TokenUsage) -> BillableTokenCounts:
    del provider  # Pricing selection does not change OpenAI-compatible usage semantics.
    if tokens.cached_input_tokens > tokens.input_tokens:
        raise CostAggregationError("cached input tokens cannot exceed input tokens")
    if tokens.reasoning_output_tokens > tokens.output_tokens:
        raise CostAggregationError("reasoning output tokens cannot exceed output tokens")
    return BillableTokenCounts(
        input_tokens=tokens.input_tokens - tokens.cached_input_tokens,
        cache_creation_input_tokens=tokens.cache_creation_input_tokens,
        cached_input_tokens=tokens.cached_input_tokens,
        output_tokens=tokens.output_tokens,
    )


def render_terminal(priced: Sequence[PricedAggregate]) -> str:
    total_tokens = TokenUsage()
    total_costs = CostBreakdown()
    lines = ["NeMo inference telemetry cost estimate", ""]
    for item in priced:
        total_tokens = total_tokens + item.aggregate.tokens
        total_costs = total_costs + item.costs
        pricing_label = "unpriced"
        if item.pricing is not None:
            pricing_label = (
                f"{item.pricing.provider}:{item.pricing.model} "
                f"(${_rate(item.pricing.input_cost_per_million)}/M in, "
                f"${_rate(item.pricing.output_cost_per_million)}/M out)"
            )
        lines.extend(
            [
                f"{item.aggregate.model_key}",
                f"  virtual_model: {item.aggregate.virtual_model or '-'}",
                f"  run_id: {item.aggregate.run_id or '-'}",
                f"  events: {item.aggregate.event_count}",
                f"  pricing: {pricing_label}",
                (
                    "  tokens: "
                    f"input={item.aggregate.tokens.input_tokens} "
                    f"output={item.aggregate.tokens.output_tokens} "
                    f"reasoning={item.aggregate.tokens.reasoning_output_tokens} "
                    f"cached_input={item.aggregate.tokens.cached_input_tokens} "
                    f"total={item.aggregate.tokens.total_tokens}"
                ),
                (
                    "  billable: "
                    f"input={item.billable_tokens.input_tokens} "
                    f"output={item.billable_tokens.output_tokens} "
                    f"cache_read={item.billable_tokens.cached_input_tokens} "
                    f"cache_write={item.billable_tokens.cache_creation_input_tokens}"
                ),
                (
                    "  cost: "
                    f"input=${item.costs.input_cost_usd:.6f} "
                    f"output=${item.costs.output_cost_usd:.6f} "
                    f"cache_read=${item.costs.cache_read_cost_usd:.6f} "
                    f"cache_write=${item.costs.cache_write_cost_usd:.6f} "
                    f"total=${item.costs.total_cost_usd:.6f}"
                ),
                "",
            ]
        )
    lines.extend(
        [
            "Total",
            (
                "  tokens: "
                f"input={total_tokens.input_tokens} "
                f"output={total_tokens.output_tokens} "
                f"reasoning={total_tokens.reasoning_output_tokens} "
                f"cached_input={total_tokens.cached_input_tokens} "
                f"total={total_tokens.total_tokens}"
            ),
            f"  estimated_cost: ${total_costs.total_cost_usd:.6f}",
            f"  priced_events: {total_costs.priced_event_count}",
            f"  unpriced_events: {total_costs.unpriced_event_count}",
        ]
    )
    return "\n".join(lines)


def render_json(priced: Sequence[PricedAggregate]) -> str:
    total_tokens = TokenUsage()
    total_costs = CostBreakdown()
    rows: list[dict[str, Any]] = []
    for item in priced:
        total_tokens = total_tokens + item.aggregate.tokens
        total_costs = total_costs + item.costs
        rows.append(
            {
                "model_key": item.aggregate.model_key,
                "virtual_model": item.aggregate.virtual_model,
                "run_id": item.aggregate.run_id,
                "event_count": item.aggregate.event_count,
                "first_seen": item.aggregate.first_seen,
                "last_seen": item.aggregate.last_seen,
                "tokens": _dataclass_dict(item.aggregate.tokens),
                "billable_tokens": _dataclass_dict(item.billable_tokens),
                "pricing": None if item.pricing is None else _dataclass_dict(item.pricing),
                "costs": _dataclass_dict(item.costs),
            }
        )
    payload = {
        "schema_version": "nemo-inference-telemetry-cost:v2",
        "generated_at": datetime.now(UTC).isoformat(),
        "formula": "openai-compatible-inclusive-usage:v2",
        "usage_semantics": {
            "input_tokens": "includes_cached_input_tokens",
            "output_tokens": "includes_reasoning_output_tokens",
        },
        "source": "nemo-inference-telemetry-jsonl",
        "totals": {
            "tokens": _dataclass_dict(total_tokens),
            "costs": _dataclass_dict(total_costs),
        },
        "rows": rows,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def fetch_models_dev_payload() -> str:
    request = urllib.request.Request(
        MODELS_DEV_URL,
        headers={"Accept": "application/json", "User-Agent": "nemo-inference-telemetry/0.1"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        final_url = response.geturl()
        if final_url != MODELS_DEV_URL:
            raise CostAggregationError(f"Unexpected redirect target: {final_url}")
        content_type = response.headers.get_content_type()
        if content_type != "application/json":
            raise CostAggregationError(f"Unexpected content type: {content_type}")
        content_length_header = response.headers.get("Content-Length")
        if content_length_header is not None:
            try:
                content_length = int(content_length_header)
            except ValueError as exc:
                raise CostAggregationError("Invalid Content-Length header") from exc
            if content_length < 0 or content_length > MAX_RESPONSE_BYTES:
                raise CostAggregationError("Pricing payload exceeds safe size limit")
        payload = response.read(MAX_RESPONSE_BYTES + 1)
        if len(payload) > MAX_RESPONSE_BYTES:
            raise CostAggregationError("Pricing payload exceeds safe size limit")
    try:
        return payload.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise CostAggregationError("Pricing payload is not valid UTF-8 JSON") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Estimate costs from NeMo inference telemetry JSONL.")
    parser.add_argument("telemetry_jsonl", type=Path, help="Path to JSONL emitted by nemo-inference-telemetry.")
    parser.add_argument("--pricing-json", type=Path, help="Pinned models.dev api.json snapshot. Defaults to live fetch.")
    parser.add_argument("--provider", help="Provider id to use or prefer, for example nvidia or openai.")
    parser.add_argument("--model", help="Pricing model id override when telemetry model ids do not match models.dev.")
    parser.add_argument("--pricing-date", help="Date label for a supplied pricing snapshot. Defaults to today.")
    parser.add_argument("--non-interactive", action="store_true", help="Fail instead of asking provider/model selection questions.")
    parser.add_argument("--format", choices=("terminal", "json"), default="terminal")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        aggregates = load_telemetry_jsonl(args.telemetry_jsonl)
        if args.pricing_json is not None:
            payload_text = args.pricing_json.read_text(encoding="utf-8")
            source_url = str(args.pricing_json)
        else:
            payload_text = fetch_models_dev_payload()
            source_url = MODELS_DEV_URL
        pricing_records = load_models_dev_pricing(
            payload_text,
            pricing_date=args.pricing_date,
            source_url=source_url,
            provider_filter=args.provider,
            model_filter=args.model,
        )
        priced = price_aggregates(
            aggregates,
            pricing_records,
            provider=args.provider,
            model=args.model,
            non_interactive=args.non_interactive,
        )
    except (OSError, CostAggregationError) as exc:
        parser.exit(2, f"error: {exc}\n")

    output = render_json(priced) if args.format == "json" else render_terminal(priced)
    print(output)
    return 0


def _resolve_pricing(
    *,
    aggregate: TelemetryAggregate,
    pricing_records: Sequence[PricingRecord],
    provider: str | None,
    model: str | None,
    non_interactive: bool,
    choice_cache: dict[str, PricingRecord],
) -> PricingRecord | None:
    cache_key = f"{provider or '*'}:{model or aggregate.model_key}"
    if cache_key in choice_cache:
        return choice_cache[cache_key]

    candidates = _candidate_pricing_records(
        aggregate.model_key,
        pricing_records,
        provider=provider,
        model=model,
    )
    if not candidates:
        if non_interactive:
            raise CostAggregationError(f"No pricing rows matched telemetry model {aggregate.model_key!r}")
        print(f"No pricing rows matched telemetry model {aggregate.model_key!r}.", file=sys.stderr)
        return None
    if len(candidates) == 1:
        choice_cache[cache_key] = candidates[0]
        return candidates[0]
    if non_interactive:
        options = ", ".join(f"{candidate.provider}:{candidate.model}" for candidate in candidates[:10])
        raise CostAggregationError(
            f"Multiple pricing rows matched telemetry model {aggregate.model_key!r}; "
            f"choose --provider/--model. Candidates: {options}"
        )

    selected = _prompt_for_pricing_choice(aggregate.model_key, candidates)
    choice_cache[cache_key] = selected
    return selected


def _candidate_pricing_records(
    telemetry_model: str,
    pricing_records: Sequence[PricingRecord],
    *,
    provider: str | None,
    model: str | None,
) -> list[PricingRecord]:
    provider_filter = provider.strip().lower() if provider else None
    model_filter = model.strip() if model else None
    model_names = {model_filter} if model_filter else _model_match_keys(telemetry_model)
    candidates = [
        record
        for record in pricing_records
        if (provider_filter is None or record.provider.lower() == provider_filter)
        and record.model in model_names
    ]
    if candidates:
        return candidates
    if model_filter is not None:
        return [
            record
            for record in pricing_records
            if (provider_filter is None or record.provider.lower() == provider_filter)
            and record.model.lower() == model_filter.lower()
        ]
    lower_model_names = {value.lower() for value in model_names}
    return [
        record
        for record in pricing_records
        if (provider_filter is None or record.provider.lower() == provider_filter)
        and record.model.lower() in lower_model_names
    ]


def _prompt_for_pricing_choice(telemetry_model: str, candidates: Sequence[PricingRecord]) -> PricingRecord:
    print(f"Select pricing provider/model for telemetry model {telemetry_model!r}:", file=sys.stderr)
    for index, candidate in enumerate(candidates, start=1):
        print(
            f"  {index}. {candidate.provider:<16} {candidate.model:<60} "
            f"input=${_rate(candidate.input_cost_per_million)}/M "
            f"output=${_rate(candidate.output_cost_per_million)}/M "
            f"cache_read=${_rate(candidate.cache_read_cost_per_million)}/M "
            f"cache_write=${_rate(candidate.cache_write_cost_per_million)}/M",
            file=sys.stderr,
        )
    while True:
        raw_choice = input(f"Choose 1-{len(candidates)}: ").strip()
        try:
            choice = int(raw_choice)
        except ValueError:
            print("Enter a number from the list.", file=sys.stderr)
            continue
        if 1 <= choice <= len(candidates):
            return candidates[choice - 1]
        print("Choice is out of range.", file=sys.stderr)


def _model_match_keys(model: str) -> set[str]:
    normalized = model.strip()
    keys = {normalized}
    if normalized.startswith("default/"):
        keys.add(normalized.removeprefix("default/"))
    suffix = normalized.rsplit("/", 1)[-1]
    keys.add(suffix)
    lowered_suffix = suffix.lower()
    if lowered_suffix.startswith("nvidia-nvidia-"):
        keys.add("nvidia/" + suffix[len("nvidia-nvidia-") :])
        keys.add("nvidia/" + suffix[len("nvidia-nvidia-") :].replace("-", "_"))
    return {key for key in keys if key}


def _telemetry_model_key(record: dict[str, Any]) -> str:
    for field_name in ("proxied_model", "response_model", "request_model"):
        value = record.get(field_name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise CostAggregationError("Telemetry record is missing proxied_model, response_model, and request_model")


def _tokens_from_record(record: dict[str, Any]) -> TokenUsage:
    input_tokens = _as_int(record.get("input_tokens"))
    cache_creation_input_tokens = _as_int(record.get("cache_creation_input_tokens"))
    cached_input_tokens = _as_int(record.get("cached_input_tokens", record.get("cache_read_input_tokens")))
    output_tokens = _as_int(record.get("output_tokens"))
    reasoning_output_tokens = _as_int(record.get("reasoning_output_tokens"))
    raw_total = record.get("total_tokens")
    total_tokens = _as_int(raw_total) if raw_total is not None else input_tokens + output_tokens
    return TokenUsage(
        input_tokens=input_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_output_tokens=reasoning_output_tokens,
        total_tokens=total_tokens,
    )


def _normalize_identifier(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise CostAggregationError(f"{field_name} must be a string")
    normalized = value.strip()
    if not IDENTIFIER_RE.fullmatch(normalized):
        raise CostAggregationError(f"{field_name} contains unsupported characters")
    return normalized


def _sanitize_cost_value(value: object, *, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise CostAggregationError(f"{field_name} cost must be numeric")
    try:
        cost = float(value)
    except ValueError as exc:
        raise CostAggregationError(f"{field_name} cost is invalid") from exc
    if cost < 0 or cost > 1_000_000 or cost != cost or cost in (float("inf"), float("-inf")):
        raise CostAggregationError(f"{field_name} cost is outside the allowed range")
    return cost


def _safe_label(value: object, *, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    text = " ".join(value.split())
    return text if text else fallback


def _optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _as_int(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _rate(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def _dataclass_dict(value: object) -> dict[str, Any]:
    return dict(value.__dict__)


if __name__ == "__main__":
    raise SystemExit(main())
