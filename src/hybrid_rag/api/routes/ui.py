"""The browser UI: one page at ``/`` and its files under ``/ui``.

Plain HTML, CSS and JavaScript, so there is no build step and no Node toolchain. The page is
static except for a JSON block with this server's UI settings. It is sent with a strict
Content-Security-Policy: scripts, styles and requests only from this origin, no inline
script, and the page cannot be framed.
"""

import html
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from hybrid_rag import __version__
from hybrid_rag.config import Settings

UI_DIR = Path(__file__).resolve().parents[2] / "ui"
_CONFIG_SLOT = "<!--ui-config-->"
_TITLE_SLOT = "{{title}}"

CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ]
)
PAGE_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # Revalidate on every load (cheap with ETags), so an upgrade never mixes old and new files.
    "Cache-Control": "no-cache",
}


def ui_config(settings: Settings) -> dict[str, object]:
    """What the page needs to know about this server. Nothing here is secret: the page is
    served without authentication."""
    return {
        "title": settings.ui.title,
        "version": __version__,
        "auth_required": settings.auth.enabled and not settings.auth.public_query,
        "example_questions": list(settings.ui.example_questions),
        "min_rerank_score": settings.abstention.min_rerank_score,
        "include_community_default": settings.generation.include_community_sources,
    }


def render_page(settings: Settings) -> str:
    template = (UI_DIR / "index.html").read_text(encoding="utf-8")
    # "<" escaped, so no value can close the script element early.
    blob = json.dumps(ui_config(settings)).replace("<", "\\u003c")
    block = f'<script id="ui-config" type="application/json">{blob}</script>'
    return template.replace(_CONFIG_SLOT, block).replace(
        _TITLE_SLOT, html.escape(settings.ui.title)
    )


class _UiFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-cache"
        return response


def mount_ui(app: FastAPI, settings: Settings) -> None:
    """Serve the page at ``/`` and its files at ``/ui/*``. The page is rendered once, at
    startup, from the settings this process runs with."""
    page = render_page(settings)

    @app.get("/", include_in_schema=False)
    async def index() -> HTMLResponse:
        return HTMLResponse(page, headers=PAGE_HEADERS)

    app.mount("/ui", _UiFiles(directory=UI_DIR / "static"), name="ui")
