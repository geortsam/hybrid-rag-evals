"""Browser tests: the web page in headless Chromium, against a real server.

The server runs in a thread on a free local port, with the deterministic fake models and
the Orbitra v2 corpus, so the page streams real answers with real citations, offline.
Every test also fails on a console error, an uncaught exception or a Content-Security-Policy
violation, unless it says which ones it expects.

    pip install -e ".[dev,browser]" && playwright install chromium
    pytest -m browser
"""

import re
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from playwright.sync_api import ConsoleMessage, Page

from hybrid_rag.api.app import create_app
from hybrid_rag.auth.keys import generate_key
from hybrid_rag.config import Settings

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "evals" / "corpus" / "orbitra_v2"
EXAMPLES = [
    "Can a workspace's region be changed after it is created?",
    "My requests fail with ORB-4012. Who can create a replacement token?",
]


def demo_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "embedding": {"kind": "fake", "dimensions": 256},
        "reranker": {"kind": "fake"},
        "llm": {"kind": "fake"},
        "chunking": {"tokenizer": "regex"},
        "generation": {"decompose_questions": True},
        "ui": {"example_questions": EXAMPLES},
        "pricing_file": str(ROOT / "config" / "pricing.yaml"),
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings.model_validate(values)


class Server:
    """The app on 127.0.0.1, in a thread, started (corpus ingested) before it returns."""

    def __init__(self, settings: Settings) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        app = create_app(settings, preload=[CORPUS])
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [sock]})
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("the test server did not start")
            time.sleep(0.05)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)


@pytest.fixture(scope="session")
def open_server() -> Iterator[str]:
    """Anyone may ask, as on the public demo."""
    server = Server(demo_settings())
    yield server.url
    server.stop()


@dataclass(frozen=True)
class Locked:
    url: str
    key: str


@pytest.fixture(scope="session")
def locked_server() -> Iterator[Locked]:
    """Questions need a key with the query scope (made for this run, valid nowhere else)."""
    new = generate_key("browser-tests", ("query",))
    static = {
        "name": "browser-tests",
        "key_sha256": new.record.key_sha256,
        "prefix": new.record.prefix,
        "scopes": ["query"],
    }
    server = Server(demo_settings(auth={"enabled": True, "static_keys": [static]}))
    yield Locked(server.url, new.key)
    server.stop()


# Records Content-Security-Policy violations, which the console may not always report.
_CSP_WATCH = """
window.__cspViolations = [];
document.addEventListener("securitypolicyviolation", (e) => {
  window.__cspViolations.push(`${e.violatedDirective} blocked ${e.blockedURI || "inline"}`);
});
"""


@dataclass
class Problems:
    """What went wrong in the page. Tests add patterns for errors they cause on purpose."""

    expected: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def unexpected(self) -> list[str]:
        return [e for e in self.errors if not any(re.search(p, e) for p in self.expected)]


@pytest.fixture
def problems(page: Page) -> Iterator[Problems]:
    found = Problems()

    def on_console(message: ConsoleMessage) -> None:
        if message.type in ("error", "warning"):
            found.errors.append(f"console {message.type}: {message.text}")

    page.on("console", on_console)
    page.on("pageerror", lambda exc: found.errors.append(f"uncaught: {exc}"))
    page.add_init_script(_CSP_WATCH)
    yield found
    if not page.is_closed() and page.url.startswith("http"):
        found.errors += [f"CSP: {v}" for v in page.evaluate("window.__cspViolations || []")]
    assert not found.unexpected(), found.unexpected()


@pytest.fixture(autouse=True)
def _watch(problems: Problems) -> Problems:
    return problems
