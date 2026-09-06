"""The Microsoft house theme, one owner file. [NFR-11]"""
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
    assert '/static/theme.css' in index and '/static/theme.css' in render
    assert "rule4" in index and "rule4" in render
    # no second definition of a theme token outside the owner file
    assert "--blue-link:" not in index and "--blue-link:" not in render
