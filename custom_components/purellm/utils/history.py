"""History folding for action turns. No Home Assistant imports — unit-testable standalone.

Why this exists (2026-09-06): replaying a text-only assistant turn such as
"Added tomatoes to the shopping list. Anything else?" as a role message makes
Ornith-1.5 imitate it under tool_choice="required" — it writes the spoken
confirmation first, never reaches the tool call, and repeats the sentence
until max_tokens. Folding the prior exchange into the user message gives the
model the context without a template to imitate: immediate clean tool call.
"""
from __future__ import annotations

import re

# An utterance that talks about a list ("...to the costco list", "the shopping list") names its own target;
# the carried list is only for utterances that name none ("Also peanut butter.").
_NAMES_A_LIST = re.compile(r"\b(lists?|shopping)\b", re.IGNORECASE)


def carry_list_name(arguments: dict | None, carried_list: str | None, user_text: str) -> str | None:
    """Return the list a follow-up add belongs on when the model named none, else None.

    Why this exists (2026-12-10): in a chain such as "Add bananas to the costco list." ->
    "Anything else?" -> "Also peanut butter.", the brain sometimes calls manage_list(add) with no
    list_name. manage_list then defaults to the Shopping list, while the spoken reply still says
    the list from the context (measured on the Qwen4 Heretic brain: 6 of 12 follow-up adds landed
    on Shopping, each announced as the other list). The list the previous turn added to is known,
    so it is filled in here instead of left to the model.

    Only for action "add", only when the call has no list_name, and never when the utterance
    itself mentions a list: there the user named a target and the default path stays as it is.
    """
    if not carried_list or not isinstance(arguments, dict):
        return None
    if str(arguments.get("action") or "").strip().lower() != "add":
        return None
    if str(arguments.get("list_name") or "").strip():
        return None
    if _NAMES_A_LIST.search(user_text or ""):
        return None
    return carried_list


def fold_history_into_user(history: list[dict] | None, user_text: str) -> str | None:
    """Return a single user-message string carrying the prior exchange, or None.

    None means "do not fold" (no history, or history contains non-string content
    such as Anthropic content blocks) — the caller then replays history as
    role messages.
    """
    if not history:
        return None
    if not all(isinstance(m.get("content"), str) for m in history):
        return None
    parts = []
    for m in history:
        who = "the user said" if m.get("role") == "user" else "you replied"
        parts.append(f'{who} "{m["content"].strip()}"')
    return "[Context: " + " and ".join(parts) + "]\nThe user now says: " + user_text
