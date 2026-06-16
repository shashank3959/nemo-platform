from __future__ import annotations

import json

import pytest
from nemo_inference_telemetry.costs import (
    CostAggregationError,
    TokenUsage,
    billable_token_counts,
    calculate_cost_breakdown,
    load_models_dev_pricing,
    load_telemetry_jsonl,
    price_aggregates,
)

MODELS_DEV_FIXTURE = json.dumps(
    {
        "nvidia": {
            "id": "nvidia",
            "name": "Nvidia",
            "models": {
                "nvidia/nemotron-3-ultra-550b-a55b": {
                    "id": "nvidia/nemotron-3-ultra-550b-a55b",
                    "name": "Nemotron 3 Ultra 550B A55B",
                    "cost": {"input": 0.5, "output": 2.5, "cache_read": 0.15},
                }
            },
        },
        "openrouter": {
            "id": "openrouter",
            "name": "OpenRouter",
            "models": {
                "nvidia/nemotron-3-ultra-550b-a55b": {
                    "id": "nvidia/nemotron-3-ultra-550b-a55b",
                    "name": "Nemotron 3 Ultra 550B A55B",
                    "cost": {"input": 0.5, "output": 2.5},
                }
            },
        },
        "openai": {
            "id": "openai",
            "name": "OpenAI",
            "models": {
                "gpt-5.4": {
                    "id": "gpt-5.4",
                    "name": "GPT-5.4",
                    "cost": {"input": 1.25, "output": 10.0, "cache_read": 0.125},
                }
            },
        },
    }
)


def test_load_telemetry_jsonl_groups_by_model_slot_and_run(tmp_path):
    telemetry_path = tmp_path / "usage.jsonl"
    telemetry_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-06-14T10:00:00+00:00",
                        "virtual_model": "sample-detail",
                        "run_id": "run-1",
                        "proxied_model": "nvidia/nemotron-3-ultra-550b-a55b",
                        "input_tokens": 100,
                        "output_tokens": 10,
                        "reasoning_output_tokens": 2,
                        "total_tokens": 112,
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-06-14T10:01:00+00:00",
                        "virtual_model": "sample-detail",
                        "run_id": "run-1",
                        "proxied_model": "nvidia/nemotron-3-ultra-550b-a55b",
                        "input_tokens": 50,
                        "output_tokens": 5,
                        "reasoning_output_tokens": 1,
                        "total_tokens": 56,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    aggregates = load_telemetry_jsonl(telemetry_path)

    assert len(aggregates) == 1
    aggregate = aggregates[0]
    assert aggregate.model_key == "nvidia/nemotron-3-ultra-550b-a55b"
    assert aggregate.virtual_model == "sample-detail"
    assert aggregate.run_id == "run-1"
    assert aggregate.event_count == 2
    assert aggregate.tokens.input_tokens == 150
    assert aggregate.tokens.output_tokens == 15
    assert aggregate.tokens.reasoning_output_tokens == 3
    assert aggregate.tokens.total_tokens == 168


def test_missing_total_does_not_add_cached_or_reasoning_subsets(tmp_path):
    telemetry_path = tmp_path / "usage.jsonl"
    telemetry_path.write_text(
        json.dumps(
            {
                "proxied_model": "nvidia/nemotron-3-ultra-550b-a55b",
                "input_tokens": 100,
                "cached_input_tokens": 30,
                "output_tokens": 12,
                "reasoning_output_tokens": 4,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    aggregate = load_telemetry_jsonl(telemetry_path)[0]

    assert aggregate.tokens.total_tokens == 112


def test_pricing_loader_can_filter_full_registry_with_unrelated_invalid_rows():
    payload = json.dumps(
        {
            "badprovider": {
                "id": "badprovider",
                "models": {
                    "bad model id with spaces": {
                        "id": "bad model id with spaces",
                        "cost": {"input": 9, "output": 9},
                    }
                },
            },
            "nvidia": {
                "id": "nvidia",
                "name": "Nvidia",
                "models": {
                    "nvidia/nemotron-3-ultra-550b-a55b": {
                        "id": "nvidia/nemotron-3-ultra-550b-a55b",
                        "name": "Nemotron 3 Ultra 550B A55B",
                        "cost": {"input": 0.5, "output": 2.5},
                    }
                },
            },
        }
    )

    records = load_models_dev_pricing(
        payload,
        pricing_date="2026-06-14",
        model_filter="nvidia/nemotron-3-ultra-550b-a55b",
    )

    assert [(record.provider, record.model) for record in records] == [
        ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")
    ]


def test_provider_questionnaire_choice_selects_pricing_row(monkeypatch, tmp_path):
    telemetry_path = tmp_path / "usage.jsonl"
    telemetry_path.write_text(
        json.dumps(
            {
                "virtual_model": "sample-detail",
                "run_id": "run-1",
                "proxied_model": "nvidia/nemotron-3-ultra-550b-a55b",
                "input_tokens": 1_000_000,
                "output_tokens": 100_000,
                "reasoning_output_tokens": 10_000,
                "total_tokens": 1_110_000,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "1")

    pricing = load_models_dev_pricing(MODELS_DEV_FIXTURE, pricing_date="2026-06-14")
    priced = price_aggregates(load_telemetry_jsonl(telemetry_path), pricing)

    assert len(priced) == 1
    assert priced[0].pricing is not None
    assert priced[0].pricing.provider == "nvidia"
    assert priced[0].billable_tokens.output_tokens == 100_000
    assert priced[0].costs.total_cost_usd == pytest.approx(0.5 + 0.25)


def test_non_interactive_requires_provider_when_multiple_rows_match(tmp_path):
    telemetry_path = tmp_path / "usage.jsonl"
    telemetry_path.write_text(
        json.dumps(
            {
                "proxied_model": "nvidia/nemotron-3-ultra-550b-a55b",
                "input_tokens": 10,
                "output_tokens": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    pricing = load_models_dev_pricing(MODELS_DEV_FIXTURE, pricing_date="2026-06-14")

    with pytest.raises(CostAggregationError, match="Multiple pricing rows"):
        price_aggregates(load_telemetry_jsonl(telemetry_path), pricing, non_interactive=True)

    priced = price_aggregates(
        load_telemetry_jsonl(telemetry_path),
        pricing,
        provider="nvidia",
        non_interactive=True,
    )
    assert priced[0].pricing is not None
    assert priced[0].pricing.provider == "nvidia"


def test_billing_subtracts_cached_input_and_does_not_double_count_reasoning():
    pricing = load_models_dev_pricing(MODELS_DEV_FIXTURE, pricing_date="2026-06-14")
    openai_pricing = next(record for record in pricing if record.provider == "openai")
    tokens = TokenUsage(
        input_tokens=1_000_000,
        cached_input_tokens=400_000,
        output_tokens=50_000,
        reasoning_output_tokens=25_000,
        total_tokens=1_075_000,
    )

    billable = billable_token_counts("openai", tokens)
    cost = calculate_cost_breakdown(pricing=openai_pricing, tokens=tokens, event_count=1)

    assert billable.input_tokens == 600_000
    assert billable.cached_input_tokens == 400_000
    assert billable.output_tokens == 50_000
    assert cost.total_cost_usd == pytest.approx(0.75 + 0.05 + 0.5)


def test_nvidia_billing_uses_the_same_inclusive_usage_semantics():
    pricing = load_models_dev_pricing(MODELS_DEV_FIXTURE, pricing_date="2026-06-14")
    nvidia_pricing = next(record for record in pricing if record.provider == "nvidia")
    tokens = TokenUsage(
        input_tokens=1_000_000,
        cached_input_tokens=400_000,
        output_tokens=50_000,
        reasoning_output_tokens=25_000,
        total_tokens=1_050_000,
    )

    billable = billable_token_counts("nvidia", tokens)
    cost = calculate_cost_breakdown(pricing=nvidia_pricing, tokens=tokens, event_count=1)

    assert billable.input_tokens == 600_000
    assert billable.cached_input_tokens == 400_000
    assert billable.output_tokens == 50_000
    assert cost.total_cost_usd == pytest.approx(0.3 + 0.06 + 0.125)


def test_pricing_provider_does_not_change_billable_token_semantics():
    tokens = TokenUsage(
        input_tokens=1_000,
        cached_input_tokens=400,
        output_tokens=50,
        reasoning_output_tokens=25,
        total_tokens=1_050,
    )

    assert billable_token_counts("nvidia", tokens) == billable_token_counts("baseten", tokens)


@pytest.mark.parametrize(
    ("tokens", "message"),
    [
        (TokenUsage(input_tokens=10, cached_input_tokens=11), "cached input tokens"),
        (TokenUsage(output_tokens=10, reasoning_output_tokens=11), "reasoning output tokens"),
    ],
)
def test_invalid_usage_subsets_fail_closed(tokens, message):
    with pytest.raises(CostAggregationError, match=message):
        billable_token_counts("nvidia", tokens)
