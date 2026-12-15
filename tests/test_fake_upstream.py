import asyncio
import json
import logging

import httpx
import pytest
import respx

from app.config import settings
from app.upstream import UpstreamClient, UpstreamError


async def test_fake_upstream_completion_roundtrip(fake_upstream):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')

    client = UpstreamClient()
    result = await client.complete(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        model="test-model",
        json_mode=True,
    )

    assert result == '{"atomic": true, "subtasks": []}'
    assert len(fake_upstream.received) == 1
    assert fake_upstream.received[0]["stream"] is False
    assert fake_upstream.received[0]["response_format"] == {"type": "json_object"}


async def test_fake_upstream_stream_content_and_tool_calls(fake_upstream):
    fake_upstream.queue_stream(pieces=["Hola ", "mundo"])
    fake_upstream.queue_stream(
        tool_calls=[{"id": "call_1", "function": {"name": "leer_archivo", "arguments": '{"path":"a.py"}'}}]
    )

    client = UpstreamClient()

    text_chunks = []
    async for piece in client.stream([{"role": "user", "content": "u"}], model="test-model"):
        text_chunks.append(piece)
    assert "".join(text_chunks) == "Hola mundo"

    tool_deltas = []
    finish_reasons = []
    async for chunk in client.stream_raw(
        [{"role": "user", "content": "u"}],
        model="test-model",
        tools=[{"type": "function", "function": {"name": "leer_archivo"}}],
        tool_choice="auto",
    ):
        if chunk["delta"].get("tool_calls"):
            tool_deltas.extend(chunk["delta"]["tool_calls"])
        finish_reasons.append(chunk["finish_reason"])

    assert tool_deltas[0]["function"]["name"] == "leer_archivo"
    assert finish_reasons[-1] == "tool_calls"
    assert len(fake_upstream.received) == 2


async def test_complete_and_stream_log_timing(fake_upstream, caplog):
    fake_upstream.queue_completion(content='{"atomic": true, "subtasks": []}')
    fake_upstream.queue_stream(pieces=["hola"])

    client = UpstreamClient()
    with caplog.at_level(logging.INFO, logger="atomic.upstream"):
        await client.complete(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            model="test-model",
            json_mode=True,
            max_tokens=512,
        )
        async for _ in client.stream_raw(
            [{"role": "user", "content": "u"}], model="test-model"
        ):
            pass

    assert "upstream_complete model=test-model duration_ms=" in caplog.text
    assert "max_tokens=512" in caplog.text
    assert "payload_chars=" in caplog.text
    assert "upstream_stream model=test-model duration_ms=" in caplog.text
    assert "ttft_ms=" in caplog.text
    assert "chunks=" in caplog.text


async def test_timeouts_become_upstream_error():
    # Modelos free lentos estallaban el timeout de 120s y httpx.ReadTimeout
    # se filtraba como traceback 500; ahora es UpstreamError uniforme (lo
    # atrapan el fallback de hoja y el handler SSE/502 de main).
    with respx.mock(base_url="http://fake-upstream.test", assert_all_called=False) as router:
        router.post("/v1/chat/completions").mock(side_effect=httpx.ReadTimeout("slow free model"))
        client = UpstreamClient()

        with pytest.raises(UpstreamError):
            await client.complete(
                [{"role": "user", "content": "u"}], model="test-model"
            )

        with pytest.raises(UpstreamError):
            async for _ in client.stream_raw(
                [{"role": "user", "content": "u"}], model="test-model"
            ):
                pass


class _SlowDripStream(httpx.AsyncByteStream):
    """Stream que gotea un chunk cada `delay` segundos: nunca dispara el
    timeout por lectura de httpx (120s), solo un deadline total lo corta."""

    def __init__(self, delay: float, pieces: int = 30) -> None:
        self._delay = delay
        self._pieces = pieces

    async def __aiter__(self):
        for i in range(self._pieces):
            chunk = {"choices": [{"index": 0, "delta": {"content": f"p{i} "}, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            await asyncio.sleep(self._delay)
        yield b"data: [DONE]\n\n"


async def test_stream_total_timeout_corta_slow_drip(monkeypatch):
    # Caso real 2026-12-15: un stream que goteaba chunks sin completar nunca
    # (9+ min); el timeout por lectura de httpx jamás lo disparó.
    monkeypatch.setattr(settings, "stream_total_timeout_seconds", 0.12)
    with respx.mock(base_url="http://fake-upstream.test", assert_all_called=False) as router:
        router.post("/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_SlowDripStream(delay=0.05),
            )
        )
        client = UpstreamClient()
        received = []
        with pytest.raises(UpstreamError, match="total timeout"):
            async for item in client.stream_raw(
                [{"role": "user", "content": "u"}], model="slow-model"
            ):
                piece = item["delta"].get("content")
                if piece:
                    received.append(piece)
        # Hubo progreso antes del corte (no es un timeout de conexión).
        assert received


async def test_stream_total_timeout_cero_desactiva(monkeypatch):
    monkeypatch.setattr(settings, "stream_total_timeout_seconds", 0.0)
    with respx.mock(base_url="http://fake-upstream.test", assert_all_called=False) as router:
        router.post("/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_SlowDripStream(delay=0.01, pieces=3),
            )
        )
        client = UpstreamClient()
        pieces = [
            item["delta"].get("content") or ""
            async for item in client.stream_raw(
                [{"role": "user", "content": "u"}], model="slow-model"
            )
        ]
        assert "".join(pieces) == "p0 p1 p2 "


async def test_complete_total_timeout(monkeypatch):
    monkeypatch.setattr(settings, "stream_total_timeout_seconds", 0.05)

    async def slow_handler(request):
        await asyncio.sleep(0.3)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ]
            },
        )

    with respx.mock(base_url="http://fake-upstream.test", assert_all_called=False) as router:
        router.post("/v1/chat/completions").mock(side_effect=slow_handler)
        client = UpstreamClient()
        with pytest.raises(UpstreamError, match="total timeout"):
            await client.complete(
                [{"role": "user", "content": "u"}], model="slow-model"
            )
