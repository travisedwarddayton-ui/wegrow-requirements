"""Two grounded themes, one owner file each, one route. [NFR-11] [FR-19]"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKENS = {"--blue-link": "#0067b8", "--blue": "#0078d4", "--blue-hover": "#106ebe", "--blue-press": "#005a9e",
          "--ink": "#0e1726", "--text": "#262626", "--muted": "#616161", "--panel": "#f5f5f5", "--gray": "#f2f2f2",
          "--tint": "#eff6fb", "--line": "#e3e3e3",
          "--sq-red": "#f25022", "--sq-green": "#7fba00", "--sq-blue": "#00a4ef", "--sq-yellow": "#ffb900"}


def test_theme_tokens_are_the_grounded_ones():
    css = (ROOT / "static" / "theme.css").read_text().lower()
    for name, value in TOKENS.items():
        assert re.search(rf"{re.escape(name)}\s*:\s*{re.escape(value)}", css), name
    assert "selawik" in css and "segoe ui" in css
    assert "border-radius:0" in css.replace(" ", "")


def test_pages_use_the_one_theme_file():
    index = (ROOT / "static" / "index.html").read_text()
    render = (ROOT / "wegrow" / "render.py").read_text()
    assert '/theme.css' in index and '/theme.css' in render
    assert "rule4" in index and "rule4" in render
    # no second definition of a theme token outside the owner file
    assert "--blue-link:" not in index and "--blue-link:" not in render


import httpx
import pytest

from wegrow.config import settings
from wegrow.main import app

# Values read from Arnaud's token file (docs/wegrow-tokens.css, S22) and where each lands in the theme.
WEGROW = {"--blue": "--primary", "--blue-hover": "--blue-dark-blue", "--blue-link": "--blue-darker-blue",
          "--text": "--neutral-gray-dark-gray", "--muted": "--neutral-gray", "--navy": "--night-night",
          "--good": "--green-green", "--warn": "--red-dark", "--line": "--neutral-gray-medium", "--gray": "--neutral-gray-light",
          "--btn-ink": "--neutral-gray-dark", "--radius-btn": "--radius-pill", "--radius-card": "--radius-card", "--radius-panel": "--radius-panel"}


def _tokens(css: str) -> dict:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return {m.group(1): m.group(2).strip().lower() for m in re.finditer(r"(--[a-z0-9-]+)\s*:\s*([^;{}]+);", css)}


def test_wegrow_theme_uses_only_arnauds_values():
    """[FR-19] every colour and radius in theme-wegrow.css is the value of a token in the source file."""
    src = _tokens((ROOT / "docs" / "wegrow-tokens.css").read_text())
    ours = _tokens((ROOT / "static" / "theme-wegrow.css").read_text())
    for name, source_name in WEGROW.items():
        assert ours[name] == src[source_name], (name, ours[name], src[source_name])
    assert "noto sans" in ours["--sans"]
    hexes = set(re.findall(r"#[0-9a-f]{6}", (ROOT / "static" / "theme-wegrow.css").read_text().lower()))
    source_hexes = set(re.findall(r"#[0-9a-f]{6}", (ROOT / "docs" / "wegrow-tokens.css").read_text().lower()))
    assert hexes <= source_hexes, hexes - source_hexes


async def test_theme_route_serves_the_selected_file(monkeypatch):
    """[FR-19]"""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        default = (await c.get("/theme.css")).text
        assert "--blue:#0078d4" in default.replace(" ", "")
        monkeypatch.setattr("wegrow.main.settings", type(settings)(theme="wegrow"))
        wg = (await c.get("/theme.css")).text
        assert "--blue:#00b0f0" in wg.replace(" ", "") and "Arnaud" in wg
        monkeypatch.setattr("wegrow.main.settings", type(settings)(theme="nonsense"))
        assert "--blue:#0078d4" in (await c.get("/theme.css")).text.replace(" ", "")
