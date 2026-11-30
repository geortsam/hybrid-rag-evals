"""POST /v1/query/stream over HTTP (ASGI, in-process): server-sent events, fully offline."""

import asyncio
import contextlib
import json
from typing import Any

import pytest
from starlette.requests import ClientDisconnect
from starlette.types import Message
from structlog.testing import capture_logs

from hybrid_rag.api.app import create_app
from hybrid_rag.domain.models import ABSTENTION_MESSAGE
from hybrid_rag.generation.fake_llm import ScriptedLLM
from hybrid_rag.providers.base import ProviderError
from tests.conftest import DIMS
from tests.integration.test_api import (
    ANSWERABLE,
    CORPUS_JSON,
    ExplodingStore,
    client_for,
    container,
)

pytestmark = pytest.mark.integration

UNANSWERABLE = "What is the capital of France?"
TWO = (
    "Refunds are issued to the original payment method [billing:c0000]. "
    "They take five business days [billing:c0000]."
)
SPLIT = "Refunds are handled by billing. They go to the original payment method [billing:c0000]."
FIXED = (
    "Refunds are handled by billing [billing:c0000]. "
    "They go to the original payment method [billing:c0000]."
)


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


async def stream(llm: ScriptedLLM | None, question: str = ANSWERABLE, **body: Any) -> Any:
    """Ask the same question streamed and plain; return (stream response, events, plain)."""
    async with await client_for(container(llm)) as c:
        r = await c.post("/v1/ingest?wait=true", json={"documents": CORPUS_JSON})
        assert r.status_code == 200, r.text
        s = await c.post("/v1/query/stream", json={"question": question, **body})
        plain = await c.post("/v1/query", json={"question": question, **body})
    return s, parse_sse(s.text), plain


async def test_events_arrive_in_order_and_done_matches_the_plain_query() -> None:
    r, events, plain = await stream(None)  # ExtractiveLLM
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache" and r.headers["x-accel-buffering"] == "no"
    names = [name for name, _ in events]
    assert names[0] == "retrieval" and names[-1] == "done"
    assert set(names[1:-1]) == {"sentence"}

    start, done = events[0][1], events[-1][1]
    assert start["generating"] is True and start["request_id"] == r.headers["x-request-id"]
    assert not any(s["cited"] for s in start["sources"])  # settled only in done
    assert [s["chunk_id"] for s in start["sources"]] == [s["chunk_id"] for s in done["sources"]]
    rebuilt = "".join(d["separator"] + d["text"] for name, d in events if name == "sentence")
    assert rebuilt == done["answer"]["text"]

    expected = plain.json()
    for body in (done, expected):
        body.pop("request_id")
        body.pop("trace")
    assert done == expected


async def test_sentences_carry_their_citations() -> None:
    _, events, _ = await stream(ScriptedLLM(lambda _: TWO))
    sentences = [d for name, d in events if name == "sentence"]
    assert [s["index"] for s in sentences] == [0, 1]
    assert [s["separator"] for s in sentences] == ["", " "]
    assert [c["key"] for c in sentences[0]["citations"]] == ["billing:c0000"]


async def test_gate_abstention_is_retrieval_then_done() -> None:
    llm = ScriptedLLM(["unused"])
    _, events, _ = await stream(llm, UNANSWERABLE)
    assert [name for name, _ in events] == ["retrieval", "done"]
    assert events[0][1]["generating"] is False and events[0][1]["sources"] == []
    assert events[1][1]["answer"]["abstained"] is True
    assert llm.calls == []  # neither request reached the model


async def test_model_abstention_streams_no_sentences() -> None:
    _, events, _ = await stream(ScriptedLLM(lambda _: ABSTENTION_MESSAGE))
    assert [name for name, _ in events] == ["retrieval", "done"]
    assert events[-1][1]["answer"]["abstention_reason"] == "model_abstained"


async def test_a_citation_repair_is_a_revised_event() -> None:
    responses = iter([SPLIT, FIXED, SPLIT, FIXED])  # the stream, then the plain query
    _, events, plain = await stream(ScriptedLLM(lambda _: next(responses)))
    assert [name for name, _ in events] == ["retrieval", "sentence", "revised", "done"]
    assert events[2][1]["answer"]["text"] == FIXED
    assert events[3][1]["answer"] == plain.json()["answer"]
    assert events[3][1]["verification"]["repaired"] is True


async def test_a_failure_mid_stream_is_an_error_event() -> None:
    llm = ScriptedLLM(lambda _: TWO)
    llm.fail_mid_stream = ProviderError("openai_compatible", "reset by 10.0.0.5:11434")
    r, events, _ = await stream(llm)
    assert r.status_code == 200  # the headers had already gone out
    names = [name for name, _ in events]
    assert names[0] == "retrieval" and names[-1] == "error" and "done" not in names
    assert events[-1][1] == {
        "request_id": r.headers["x-request-id"],
        "error": "upstream_model_unavailable",
        "detail": "provider=openai_compatible",
    }
    assert "10.0.0.5" not in r.text
    assert llm.open_streams == 0


async def test_failures_before_the_stream_are_ordinary_http_errors() -> None:
    async with await client_for(container(store=ExplodingStore(DIMS))) as c:
        r = await c.post("/v1/query/stream", json={"question": ANSWERABLE})
    assert r.status_code == 500
    assert r.headers["content-type"] == "application/json"
    assert r.json()["error"] == "internal_error"


async def test_validation_applies_to_the_stream_too() -> None:
    async with await client_for(container()) as c:
        r = await c.post(
            "/v1/query/stream", json={"question": ANSWERABLE, "filters": {"trust": "community"}}
        )
        empty = await c.post("/v1/query/stream", json={"question": ""})
    assert r.status_code == 422 and "include_community" in r.text
    assert empty.status_code == 422


async def test_stream_logs_query_completed_with_stream_timings() -> None:
    # The app configures logging when it is created, so create it before capturing.
    async with await client_for(container(ScriptedLLM(lambda _: TWO + " Thanks"))) as c:
        await c.post("/v1/ingest?wait=true", json={"documents": CORPUS_JSON})
        with capture_logs() as logs:
            await c.post("/v1/query/stream", json={"question": ANSWERABLE})
            await c.post("/v1/query", json={"question": ANSWERABLE})
    completed = [e for e in logs if e["event"] == "query.completed"]
    streamed = next(e for e in completed if e["streamed"])
    assert any(not e["streamed"] for e in completed)
    assert streamed["stream"]["early_sentences"] == 2
    assert streamed["stream"]["first_token_ms"] <= streamed["stream"]["first_sentence_ms"]
    assert streamed["n_citations"] == 1 and "question" not in streamed


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
async def test_a_client_disconnect_closes_the_model_stream(spec: str) -> None:
    """Raw ASGI, so the client can go away after the first sentence.

    ASGI 2.3 servers report it with an http.disconnect message; from 2.4 the next send fails.
    """
    llm = ScriptedLLM(lambda _: TWO + " " + TWO)
    c = container(llm)
    async with await client_for(c) as http:
        await http.post("/v1/ingest?wait=true", json={"documents": CORPUS_JSON})
    app = create_app(container=c)
    body = json.dumps({"question": ANSWERABLE}).encode()
    sent: list[bytes] = []
    got_sentence = asyncio.Event()
    delivered = False

    async def receive() -> Message:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await got_sentence.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            sent.append(chunk)
            if b"event: sentence" in chunk:
                got_sentence.set()
                if spec == "2.4":
                    raise OSError("connection reset by peer")
                await asyncio.sleep(0.01)  # let the disconnect land mid-stream

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/query/stream",
        "raw_path": b"/v1/query/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"host", b"test")],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
    }
    with capture_logs() as logs, contextlib.suppress(ClientDisconnect):
        await asyncio.wait_for(app(scope, receive, send), timeout=5)
    streamed = b"".join(sent)
    assert b"event: sentence" in streamed and b"event: done" not in streamed
    assert llm.open_streams == 0
    assert any(e["event"] == "query.stream_disconnected" for e in logs)
