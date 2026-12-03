"""
System prompts and customer-facing messages, kept as editable Markdown files.

`load("general")` returns the text of `general.md` with `{{brand}}` replaced by `brand.md`,
so the company identity and tone are written once and shared by every agent. A missing file
fails at import time (server start-up), never mid-conversation. See README.md here for
which file is used where and the placeholders each one must keep.
"""

from pathlib import Path

_DIR = Path(__file__).parent


def _read(name: str) -> str:
    return (_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


BRAND = _read("brand")


def load(name: str) -> str:
    """Text of app/prompts/<name>.md, with `{{brand}}` replaced by brand.md."""
    return _read(name).replace("{{brand}}", BRAND)
