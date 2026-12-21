"""Building the warning that is added to the prompt.

Two modes:
- "hint" (default): the warning says that an answer to a similar question was
  rejected, and why, without quoting it. Quoting it made small models copy it.
  No text from other conversations reaches the prompt.
- "quote": the rejected answers are quoted. They come from earlier
  conversations, possibly with other users, so they are treated as untrusted
  text: cut to a fixed length, quoted between tags that they cannot close, and
  labelled as examples only.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .config import Settings
from .models import AnswerRecord

_TAG = re.compile(r"</?\s*rejected_answer[^>]*>", re.IGNORECASE)
_REASON = re.compile(r"[^\w \-]", re.UNICODE)


def _clean_answer(text: str, max_chars: int) -> str:
    text = _TAG.sub("", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + " [...]"
    return text


def _clean_reason(reason: str | None) -> str:
    if not reason:
        return "unsatisfactory"
    return _REASON.sub("", reason)[:40].strip() or "unsatisfactory"


def build_warning(rejections: Sequence[AnswerRecord], settings: Settings) -> str:
    if settings.warning_mode != "quote":
        reasons = list(dict.fromkeys(_clean_reason(r.reason) for r in rejections))
        return settings.hint_template.format(reasons=", ".join(reasons), count=len(rejections))
    blocks = []
    for r in rejections:
        blocks.append(
            f'<rejected_answer reason="{_clean_reason(r.reason)}">\n'
            f"{_clean_answer(r.answer, settings.max_answer_chars)}\n"
            "</rejected_answer>"
        )
    return settings.warning_template.format(answers="\n".join(blocks))


def extract_question(messages: Any) -> str | None:
    """Return the text of the last user message of an OpenAI-style chat."""
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip() or None
        if isinstance(content, list):
            parts = [
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            text = " ".join(p for p in parts if p).strip()
            return text or None
        return None
    return None


def inject_warning(messages: list[dict], warning: str) -> list[dict]:
    """Return a new message list with the warning added as system text.

    The original list and dicts are left untouched.
    """
    new = list(messages)
    first = new[0] if new else None
    if (
        isinstance(first, dict)
        and first.get("role") == "system"
        and isinstance(first.get("content"), str)
    ):
        new[0] = {**first, "content": first["content"] + "\n\n" + warning}
    else:
        new.insert(0, {"role": "system", "content": warning})
    return new
