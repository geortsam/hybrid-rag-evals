"""The browser UI: served at /, with strict headers, this server's settings in the page, and
the page's markup and script kept in step with each other and with the CSP."""

import json
import re

import httpx

from hybrid_rag.api.app import create_app
from hybrid_rag.api.routes.ui import UI_DIR
from hybrid_rag.config import Settings

PAGE = (UI_DIR / "index.html").read_text(encoding="utf-8")
SCRIPT = (UI_DIR / "static" / "app.js").read_text(encoding="utf-8")
STATIC_FILES = sorted(p for p in (UI_DIR / "static").iterdir() if p.is_file())
CONFIG_BLOCK = re.compile(r'<script id="ui-config" type="application/json">(.*?)</script>', re.S)


def _settings(auth: bool = True, public: bool = False, **ui: object) -> Settings:
    return Settings.model_validate(
        {
            "ui": ui,
            "auth": {"enabled": auth, "public_query": public},
            "abstention": {"min_rerank_score": 0.2},
        }
    )


async def _get(settings: Settings, *paths: str) -> list[httpx.Response]:
    transport = httpx.ASGITransport(app=create_app(settings))
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return [await client.get(path) for path in paths]


def _config(page: str) -> dict[str, object]:
    match = CONFIG_BLOCK.search(page)
    assert match, "the settings block is missing"
    config: dict[str, object] = json.loads(match.group(1))
    return config


async def test_the_page_carries_this_server_s_settings() -> None:
    examples = ["What does error ORB-4012 mean?", "Which plan includes SSO?"]
    [page] = await _get(_settings(title="Docs desk", example_questions=examples), "/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "<title>Docs desk</title>" in page.text
    config = _config(page.text)
    assert config["title"] == "Docs desk"
    assert config["auth_required"] is True
    assert config["example_questions"] == examples
    assert config["min_rerank_score"] == 0.2
    assert config["include_community_default"] is False
    [open_page] = await _get(_settings(public=True), "/")
    assert _config(open_page.text)["auth_required"] is False  # anyone may ask: no key prompt


async def test_the_page_and_its_files_carry_strict_headers() -> None:
    [page, script, style] = await _get(_settings(), "/", "/ui/app.js", "/ui/app.css")
    policy = page.headers["content-security-policy"]
    for rule in ("default-src 'none'", "script-src 'self'", "connect-src 'self'"):
        assert rule in policy
    assert "frame-ancestors 'none'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy
    assert page.headers["x-content-type-options"] == "nosniff"
    assert page.headers["referrer-policy"] == "no-referrer"
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]
    assert style.status_code == 200 and style.headers["content-type"].startswith("text/css")
    for response in (script, style):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["cache-control"] == "no-cache"


async def test_settings_cannot_break_out_of_the_page() -> None:
    evil = "</script><script>alert(1)</script>"
    [page] = await _get(_settings(title=evil, example_questions=[evil]), "/")
    assert "<script>alert(1)" not in page.text
    config = _config(page.text)
    assert config["title"] == evil
    assert config["example_questions"] == [evil]


async def test_the_ui_can_be_turned_off() -> None:
    [page, script] = await _get(_settings(enabled=False), "/", "/ui/app.js")
    assert page.status_code == 404
    assert script.status_code == 404


async def test_the_page_is_served_without_a_key_and_stays_out_of_the_api_schema() -> None:
    [page, schema] = await _get(_settings(auth=True), "/", "/openapi.json")
    assert page.status_code == 200  # the API routes still require a key
    paths = schema.json()["paths"]
    assert "/" not in paths
    assert not any(path.startswith("/ui") for path in paths)


def test_every_element_the_script_looks_up_is_in_the_page() -> None:
    used = set(re.findall(r'byId\("([\w-]+)"\)', SCRIPT))
    present = set(re.findall(r'\sid="([\w-]+)"', PAGE))
    assert used, "the script looks elements up with byId"
    assert used <= present, f"missing from index.html: {sorted(used - present)}"


def test_the_page_needs_no_inline_code() -> None:
    """The CSP allows no inline script or style. The only inline script is the JSON settings
    block, added when the page is served."""
    assert all("src=" in attrs for attrs in re.findall(r"<script\b([^>]*)>", PAGE))
    assert not re.search(r"\sstyle=", PAGE)
    assert not re.search(r"\son[a-z]+=", PAGE)


def test_server_text_is_never_parsed_as_html() -> None:
    """Passages are quoted from documents, which may be untrusted: the script builds every
    element itself and inserts server text as text."""
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in SCRIPT


def test_the_page_loads_nothing_from_other_sites() -> None:
    """No CDN, no web fonts: the page works offline and tells no third party who uses it."""
    svg_namespace = "http://www.w3.org/2000/svg"
    for path in [UI_DIR / "index.html", *STATIC_FILES]:
        urls = set(re.findall(r"https?://[^\s\"')]+", path.read_text(encoding="utf-8")))
        assert urls <= {svg_namespace}, f"{path.name} refers to {sorted(urls)}"
