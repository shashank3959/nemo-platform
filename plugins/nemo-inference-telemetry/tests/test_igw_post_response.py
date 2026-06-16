from __future__ import annotations

import asyncio
import json
from datetime import datetime
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from fastapi import Request
from fastapi.responses import StreamingResponse
from multidict import CIMultiDict, CIMultiDictProxy
from nemo_inference_telemetry.middleware import InferenceTelemetryMiddleware
from nemo_platform.types.inference import ModelProvider, ServedModelMapping
from nemo_platform.types.inference.virtual_model import VirtualModel as SDKVirtualModel
from nmp.core.inference_gateway.api.middleware_registry import (
    MiddlewareRegistry,
    ResolvedMiddlewareCall,
)
from nmp.core.inference_gateway.api.model_cache import ModelCache, ModelProviderInfo
from nmp.core.inference_gateway.api.proxy import virtual_model_proxy


async def _read_streaming_response(response: StreamingResponse) -> bytes:
    chunks: list[bytes] = []
    async for chunk in response.body_iterator:
        if isinstance(chunk, str):
            chunks.append(chunk.encode())
        else:
            chunks.append(bytes(chunk))
    return b"".join(chunks)


@pytest.fixture
def mock_proxy_response():
    response = Mock(spec=aiohttp.ClientResponse)
    response.status = 200
    response.headers = CIMultiDictProxy(CIMultiDict([("content-type", "application/json")]))
    response.closed = False
    response.close = Mock()
    return response


@pytest.fixture
def mock_proxy_client(mock_proxy_response):
    client = Mock(spec=aiohttp.ClientSession)
    client.request = AsyncMock(return_value=mock_proxy_response)
    return client


@pytest.mark.asyncio
async def test_igw_post_response_telemetry_records_slot_and_usage(
    tmp_path,
    mock_proxy_client,
    mock_proxy_response,
):
    output_path = tmp_path / "igw-usage.jsonl"
    mock_proxy_response.read = AsyncMock(
        return_value=json.dumps(
            {
                "id": "chatcmpl-post",
                "object": "chat.completion",
                "created": 1,
                "model": "nvidia/nvidia/nemotron-3-ultra",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 321,
                    "completion_tokens": 45,
                    "total_tokens": 366,
                    "completion_tokens_details": {"reasoning_tokens": 9},
                    "prompt_tokens_details": {"cached_tokens": 11},
                },
            }
        ).encode()
    )

    workspace = "default"
    vm_name = "sample-detail"
    model_entity_id = "default/nvidia-nvidia-nemotron-3-ultra"
    served_model_name = "nvidia/nvidia/nemotron-3-ultra"

    model_cache = ModelCache()
    model_cache.update_model_info(
        ModelProviderInfo(
            model_provider=ModelProvider(
                workspace="default",
                name="inference-api",
                host_url="https://inference-api.nvidia.com",
                created_at=datetime.now(),
                updated_at=datetime.now(),
                served_models=[
                    ServedModelMapping(
                        model_entity_id=model_entity_id,
                        served_model_name=served_model_name,
                    )
                ],
                status="READY",
            )
        )
    )
    model_cache.rebuild_model_entity_map()

    plugin = InferenceTelemetryMiddleware()
    registry = MiddlewareRegistry(plugins={"nemo-inference-telemetry": plugin})
    registry.post_response_middleware_calls[(workspace, vm_name)] = [
        ResolvedMiddlewareCall(
            plugin_name="nemo-inference-telemetry",
            config_type="telemetry_config",
            resolved_config=await plugin.validate_middleware_config(
                "telemetry_config",
                {"output_path": str(output_path), "run_id": "igw-test-run"},
            ),
        )
    ]

    request = Mock(spec=Request)
    request.method = "POST"
    request.headers = {
        "content-type": "application/json",
        "x-request-id": "igw-req-1",
        "x-agent-eval-run-id": "header-run",
    }
    request.query_params = {}
    request.app = SimpleNamespace(state=SimpleNamespace(pending_post_response_tasks=[]))

    response = await virtual_model_proxy(
        request=request,
        workspace=workspace,
        vm_name=vm_name,
        virtual_model=SDKVirtualModel(
            id=f"{workspace}/{vm_name}",
            entity_id=f"{workspace}/{vm_name}",
            name=vm_name,
            workspace=workspace,
            parent=workspace,
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-01T00:00:00Z",
            default_model_entity=model_entity_id,
            request_middleware=[],
            response_middleware=[],
            post_response_middleware=[
                {
                    "name": "nemo-inference-telemetry",
                    "config_type": "telemetry_config",
                    "config": {"output_path": str(output_path)},
                }
            ],
        ),
        trailing_uri="v1/chat/completions",
        json_body={"model": vm_name, "messages": [{"role": "user", "content": "hi"}]},
        http_client=mock_proxy_client,
        model_cache=model_cache,
        registry=registry,
    )

    body = json.loads(await _read_streaming_response(cast(StreamingResponse, response)))
    assert body["model"] == model_entity_id

    pending = request.app.state.pending_post_response_tasks
    assert len(pending) == 1
    await asyncio.wait_for(asyncio.gather(*pending), timeout=1)

    record = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["request_id"] == "igw-req-1"
    assert record["workspace"] == "default"
    assert record["virtual_model"] == "sample-detail"
    assert record["request_model"] == model_entity_id
    assert record["proxied_model"] == served_model_name
    assert record["response_model"] == model_entity_id
    assert record["run_id"] == "igw-test-run"
    assert record["captured_request_headers"] == {"x-agent-eval-run-id": "header-run"}
    assert record["input_tokens"] == 321
    assert record["output_tokens"] == 45
    assert record["total_tokens"] == 366
    assert record["cached_input_tokens"] == 11
    assert record["reasoning_output_tokens"] == 9
