"""PureLLM Conversation Entity - Pure LLM Voice Assistant v5.0.

This is the main conversation entity that handles ALL voice commands
through the LLM pipeline with tool calling and STREAMING TTS support.
"""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from datetime import datetime
from typing import Any, TYPE_CHECKING

# Conversation history settings
CONVERSATION_TIMEOUT_SECONDS = 300  # 5 minutes - conversations expire after this

# Spoken verbatim when the LLM calls report_garbled_speech. Must match the
# canned reply the configured prompt promises for unintelligible input.
_GARBLED_SPEECH_REPLY = "Sorry, I didn't catch that — can you repeat it?"
FOLLOWUP_TIMEOUT_SECONDS = 30  # 30 seconds - pending follow-ups expire quickly (voice pipeline keeps mic open only a few seconds)
MAX_CONVERSATION_HISTORY = 2  # Max message pairs to keep per conversation (reduced for token budget)

# Phrases that should skip forced tool calling
_DISMISSALS = frozenset({
    "no", "nope", "nah", "done", "stop", "never mind", "nevermind",
    "no thanks", "no thank you", "thanks", "thank you",
    "thats all", "that's all",
    "thats it", "that's it", "nothing", "all done", "im good",
    "i'm good", "not right now", "cancel", "no more", "nothing else",
    "all set", "im done", "i'm done", "enough", "thats enough",
    "that's enough", "no i'm good", "no im good", "no i'm fine",
    "no im fine", "nah i'm good", "nah im good", "no that's ok",
    "no thats ok", "no that's fine", "no thats fine",
})

# Prefixes that signal a dismissal when responding to a follow-up offer.
# Used for fuzzy matching when exact _DISMISSALS match misses.
_DISMISSAL_PREFIXES = ("no", "nah", "nope", "not ", "don't", "dont")

# Action words that indicate the user wants to DO something, not dismiss.
# Prevents false-positive dismissal matching on e.g. "no, set it to 70".
_ACTION_WORDS = frozenset({
    "set", "raise", "lower", "change", "turn", "adjust", "make",
    "increase", "decrease", "up", "down", "degrees", "mode",
})


async def _already_resolved(value: dict) -> dict:
    """Awaitable wrapper so a precomputed tool result can join asyncio.gather."""
    return value


def _describe_search(tool_call: dict, previous: str | None) -> str:
    """Human phrase for a music search that found nothing ("X by Y").

    Keeps the FIRST description of the turn: the model narrows its query on each
    retry ("Passive Aggressive Her" → "Wale"), so the last attempt is the least
    like what the user actually asked for.
    """
    if previous:
        return previous
    try:
        args = json.loads(tool_call["function"]["arguments"] or "{}")
    except (json.JSONDecodeError, TypeError):
        return "that"
    query = (args.get("query") or args.get("album") or "").strip()
    artist = (args.get("artist") or "").strip()
    if not query:
        return f"anything by {artist}" if artist else "that"
    return f"\"{query}\"" + (f" by {artist}" if artist else "")


def _is_followup_dismissal(cleaned_text: str) -> bool:
    """Check if text is likely a dismissal in follow-up context.

    More lenient than exact _DISMISSALS matching — catches phrases like
    "no I'm fine", "nah that's alright", "not right now thanks", etc.
    Only used when is_followup_response is True to avoid false positives.
    """
    # Already caught by exact match — shouldn't reach here, but be safe
    if cleaned_text in _DISMISSALS:
        return True

    # Starts with a dismissal prefix and doesn't contain action words
    # e.g. "no I'm fine" matches, but "no, set it to 70" does not.
    words = cleaned_text.split()
    if any(cleaned_text.startswith(p) for p in _DISMISSAL_PREFIXES):
        if not any(w in _ACTION_WORDS for w in words):
            return True

    return False


# Map HA language codes to language names for system prompt injection.
# Only the target language is mentioned — never list alternatives, which primes
# the model to produce the wrong language.
_LANG_CODE_TO_NAME: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "pl": "Polish",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fi": "Finnish",
    "he": "Hebrew",
}

# Regex that strips everything except word chars, spaces, and apostrophes.
# This normalizes STT punctuation like "No, thank you." → "no thank you"
# while preserving apostrophes needed for "that's all", "i'm good", etc.
_PUNCT_RE = re.compile(r"[^\w\s']")

# Known Whisper STT misrecognitions mapped to their correct forms.
# Keys are what Whisper says, values are what was actually spoken.
# Replacements are whole-word only (case-insensitive) to avoid false matches.
# Add entries here whenever Whisper consistently mishears an artist/word.
_STT_WORD_CORRECTIONS: dict[str, str] = {
    "PZ": "Peezy",
    # "Sala" is the only Spanish room name in the house; Voxtral hears it as
    # "cellar" (observed 2026-07-21: "Open the cellar."). There is no cellar.
    "cellar": "sala",
}
_STT_CORRECTIONS_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in _STT_WORD_CORRECTIONS) + r")\b",
    re.IGNORECASE,
)


def _apply_stt_corrections(text: str) -> str:
    """Replace known Whisper misrecognitions with their correct forms."""
    if not _STT_WORD_CORRECTIONS:
        return text
    def _replace(m: re.Match) -> str:
        # Preserve the correct replacement regardless of input case
        return _STT_WORD_CORRECTIONS[next(
            k for k in _STT_WORD_CORRECTIONS if k.lower() == m.group(0).lower()
        )]
    return _STT_CORRECTIONS_RE.sub(_replace, text)


# Voice commands overwhelmingly begin with one of these action words, and
# STT near-homophone slips on the FIRST word ("clothes the garage") produce
# commands the LLM can't ground. Bias ONLY the leading token toward this
# vocabulary; the rest of the utterance is never touched, so mid-sentence
# words ("add clothes to the list") are safe.
_LEADING_COMMAND_VOCAB: list[str] = [
    "close", "open", "lower", "raise", "set", "start", "stop", "play",
    "turn", "next", "previous", "shuffle",
]
# Known first-word mishears that score below the fuzzy cutoff.
_LEADING_STT_OVERRIDES: dict[str, str] = {
    "clothes": "close",
}
# 0.75 measured against real vocab: catches "opens"/"flower"/"starts",
# rejects "please"(0.60)/"place"(0.67)/"clouds"(0.73). Don't lower it.
_LEADING_FUZZY_CUTOFF = 0.75


def _apply_leading_command_bias(text: str) -> str:
    """Correct a misheard FIRST word toward the command-starter vocabulary."""
    words = text.split()
    if not words:
        return text
    first_raw = words[0]
    first = _PUNCT_RE.sub("", first_raw).lower()
    if not first or first in _LEADING_COMMAND_VOCAB:
        return text
    replacement = _LEADING_STT_OVERRIDES.get(first)
    if replacement is None:
        matches = difflib.get_close_matches(
            first, _LEADING_COMMAND_VOCAB, n=1, cutoff=_LEADING_FUZZY_CUTOFF
        )
        replacement = matches[0] if matches else None
    if replacement is None:
        return text
    _LOGGER.debug(
        "Leading command bias: %r -> %r in %r", first_raw, replacement, text
    )
    return " ".join([replacement, *words[1:]])


def _clean_for_match(text: str) -> str:
    """Normalize user text for dismissal matching.

    Strips all punctuation except apostrophes, lowercases, and collapses whitespace.
    """
    return " ".join(_PUNCT_RE.sub("", text.lower()).split())


# STT often returns common variations for affirmative/negative answers.
# These groups are used by ask_and_act to accept "yeah" when the automation
# only listed "yes", etc.  Without them, a slight STT variation falls through
# to the LLM, which then says "Done" without running the action.
_AFFIRMATIVE_TOKENS = frozenset({
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "k",
    "fine", "alright", "all right", "go ahead", "do it",
    "please", "yes please", "affirmative", "confirm", "confirmed",
    "absolutely", "definitely", "of course",
})
_NEGATIVE_TOKENS = frozenset({
    "no", "nope", "nah", "no thanks", "no thank you", "negative",
    "cancel", "stop", "don't", "dont", "never mind", "nevermind",
    "not now", "not right now",
})


def _is_affirmative(cleaned: str) -> bool:
    return cleaned in _AFFIRMATIVE_TOKENS


def _is_negative(cleaned: str) -> bool:
    return cleaned in _NEGATIVE_TOKENS


_ONES_WORDS = (
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS_WORDS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)


def _under_thousand_to_words(n: int) -> str:
    if n < 20:
        return _ONES_WORDS[n]
    if n < 100:
        rem = n % 10
        return _TENS_WORDS[n // 10] + ("" if rem == 0 else " " + _ONES_WORDS[rem])
    rem = n % 100
    return _ONES_WORDS[n // 100] + " hundred" + ("" if rem == 0 else " " + _under_thousand_to_words(rem))


def _int_to_words(n: int) -> str:
    """Render a non-negative int <= 999_999_999_999 as English words (no 'and')."""
    if n == 0:
        return "zero"
    if n < 0:
        return "minus " + _int_to_words(-n)
    parts: list[str] = []
    for divisor, label in (
        (1_000_000_000_000, "trillion"),
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
        (1_000, "thousand"),
        (1, ""),
    ):
        if n >= divisor:
            count = n // divisor
            n %= divisor
            chunk = _under_thousand_to_words(count)
            parts.append(chunk + (" " + label if label else ""))
    return " ".join(parts).strip()


def _year_to_words(year: int) -> str:
    """Pronounce a 4-digit year naturally (1999 -> nineteen ninety-nine, 2024 -> twenty twenty-four)."""
    if 1100 <= year <= 1999 or 2010 <= year <= 2099:
        first = year // 100
        second = year % 100
        if second == 0:
            return _under_thousand_to_words(first) + " hundred"
        if second < 10:
            # 2005 -> "two thousand five" reads more natural than "twenty oh five"
            return _int_to_words(year)
        return _under_thousand_to_words(first) + " " + _under_thousand_to_words(second)
    return _int_to_words(year)


def _decimal_to_words(integer_part: str, fractional_part: str) -> str:
    int_words = _int_to_words(int(integer_part)) if integer_part else "zero"
    frac_digits = " ".join(_ONES_WORDS[int(d)] if d != "0" else "zero" for d in fractional_part)
    return f"{int_words} point {frac_digits}"


def _spoken_time(hour: int, minute: int, period: str | None) -> str:
    """Render a clock time. period is 'AM'/'PM' or None for 24h format."""
    period_word = ""
    if period:
        period_word = " " + period.upper()
        if hour == 12 and minute == 0 and period.upper() == "AM":
            return "midnight"
        if hour == 12 and minute == 0 and period.upper() == "PM":
            return "noon"
    h_word = _int_to_words(hour)
    if minute == 0:
        return f"{h_word} o'clock{period_word}" if not period else f"{h_word}{period_word}"
    if minute < 10:
        return f"{h_word} oh {_ONES_WORDS[minute]}{period_word}"
    return f"{h_word} {_under_thousand_to_words(minute)}{period_word}"


def _money_to_words(dollars_str: str, cents_str: str | None) -> str:
    dollars = int(dollars_str.replace(",", ""))
    if cents_str:
        cents = int(cents_str)
        if dollars == 0 and cents > 0:
            return f"{_int_to_words(cents)} cent{'s' if cents != 1 else ''}"
        if cents == 0:
            return f"{_int_to_words(dollars)} dollar{'s' if dollars != 1 else ''}"
        return f"{_int_to_words(dollars)} dollar{'s' if dollars != 1 else ''} and {_int_to_words(cents)} cent{'s' if cents != 1 else ''}"
    return f"{_int_to_words(dollars)} dollar{'s' if dollars != 1 else ''}"


# Compiled patterns (module-level — cheap to reuse).
_RE_TIME_12H = re.compile(r"\b(\d{1,2}):(\d{2})\s*([AaPp]\.?[Mm]\.?)\b")
_RE_TIME_24H = re.compile(r"(?<![\d])(\d{1,2}):(\d{2})(?![\d:])")
_RE_TIME_HOUR_PERIOD = re.compile(r"\b(\d{1,2})\s*([AaPp]\.?[Mm]\.?)\b")
_RE_PHONE = re.compile(r"\b(\d{3})[-.\s](\d{3})[-.\s](\d{4})\b")
_RE_PHONE_PAREN = re.compile(r"\(\s*(\d{3})\s*\)\s*(\d{3})[-.\s]?(\d{4})\b")
_RE_MONEY = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})*|\d+)(?:\.(\d{1,2}))?")
_RE_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_RE_YEAR = re.compile(r"(?<![\w/.])(1[1-9]\d{2}|20\d{2})(?![\d.])")
_RE_RANGE = re.compile(r"(?<![\w-])(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\b")
_RE_SIGNED_NUMBER = re.compile(r"(?<![\w.])([-–—−+])(\d+(?:\.\d+)?)\b")
_RE_DECIMAL = re.compile(r"(?<![\w])(\d*)\.(\d+)(?!\d*\s*(?:GB|MB|KB|TB|MHz|GHz|kHz|km|mph|kmh|°))")
_RE_BIG_INT = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d{4,})(?!\w)")
_RE_SMALL_INT = re.compile(r"(?<![\w.])(\d{1,3})(?!\w)")
# Scale letter is optional but its preceding whitespace must only be consumed
# WITH the letter — a trailing \s* here glued the next word on ("85° and" ->
# "eighty five degreesand").
_RE_DEGREES = re.compile(r"(\d+)\s*°(?:\s*([FCK]))?")
_RE_AMPERSAND = re.compile(r"\s&\s")
_RE_AT_SIGN = re.compile(r"\s*@\s*")
_RE_DEGREES_FAHRENHEIT = re.compile(r"\bdegrees Fahrenheit\b", re.IGNORECASE)
_RE_FAHRENHEIT = re.compile(r"\bFahrenheit\b", re.IGNORECASE)
_RE_HASH_NUMBER = re.compile(r"#(\d+)")
_RE_MARKDOWN_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_RE_MARKDOWN_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_RE_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RE_MARKDOWN_HEADER = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_RE_MULTI_SPACE = re.compile(r"\s{2,}")

# Emoji and pictographs — TTS engines either skip them (dead air) or try to
# pronounce them; a degenerate LLM can emit hundreds in a row. Covers the
# emoji/pictograph planes, misc symbols + dingbats, and the joiners/modifiers
# (VS16, ZWJ, keycap) that would otherwise survive as orphans. Deliberately
# excludes ° (U+00B0) and other Latin-1 signs the normalizer handles.
_RE_EMOJI = re.compile(
    "["
    "\U0001F000-\U0001FAFF"  # emoji, pictographs, symbols-extended
    "☀-➿"          # misc symbols + dingbats
    "⬀-⯿"          # misc symbols and arrows (⭐ etc.)
    "️‍⃣"     # variation selector, ZWJ, keycap combiner
    "]+"
)

# One sentence (or line) plus its trailing whitespace, for degeneration
# collapse. Newlines terminate a chunk so line-repeated loops split cleanly.
_RE_SENTENCE_CHUNK = re.compile(r"[^.!?\n]+(?:[.!?…]+|\n+|$)\s*")

# Hard ceiling on spoken response length (~70s of TTS). Legit voice answers
# top out around 700 chars (web-search summaries); anything past this is a
# runaway generation.
_RESPONSE_MAX_CHARS = 1200

# 2026-09-28 v8.8.0: release the post-tool synthesis reply sentence by sentence
# (utils/sentence_stream.py) so TTS starts on the first sentence instead of the
# last token. False restores whole-reply buffering exactly.
_STREAM_SENTENCES = True

# Ceiling for turns that called NO tools (chitchat, mishears, compliments).
# 2026-07-24 incident: "You're beautiful." → no intent match → all 24 tools
# offered → every brain tested (qwen and gemma alike) answered with a
# multi-hundred-char capabilities monologue of NON-repeating sentences, which
# the dedupe pass can't touch — 1147 chars reached TTS (~90s of speech).
# A tool-less turn has nothing to report; anything past two sentences is
# prompt-induced rambling.
# 2026-07-27 v7.66.0: raised 2/300 -> 5/700. The 07-24 incident was caused by
# the SMART-HOME prompt being used for chitchat, which made every brain recite
# its capabilities; conversational turns now get CONVERSATION_MODE_PROMPT, which
# forbids exactly that, so the cap no longer has to do the prompt's job. It stays
# as a runaway backstop — this text is spoken aloud, and ~700 chars is already
# ~50s of TTS. Lower these two numbers first if replies feel long-winded.
_CONVERSATIONAL_MAX_SENTENCES = 5
_CONVERSATIONAL_MAX_CHARS = 700


def _sanitize_llm_response(text: str, *, conversational: bool = False) -> str:
    """Collapse degenerate LLM output before it reaches TTS or history.

    2026-07-10 incident: on garbage STT input the brain looped one sentence
    33 times, cycled a 4-sentence monologue to 2,269 chars, and emitted ~300
    emoji — all spoken verbatim by the satellites. Three defenses, in order:
    strip emoji, drop any sentence already said verbatim in this response
    (catches both A-A-A and A-B-C-A-B-C loops; legit answers never repeat a
    sentence verbatim), then hard-cap total length at a sentence boundary.
    """
    if not text:
        return text

    # The canned garble reply is FINAL — no conditionals, no follow-up
    # (v7.49.0 rule). When the model writes it into content itself (instead
    # of calling report_garbled_speech) it tends to ramble menus/apologies
    # after it; collapse the whole response to exactly the canned reply.
    if "sorry, i didn't catch that" in text.lower().replace("’", "'"):
        return _GARBLED_SPEECH_REPLY

    original_len = len(text)
    text = _RE_EMOJI.sub("", text)

    seen: set[str] = set()
    kept: list[str] = []
    dropped = 0
    for match in _RE_SENTENCE_CHUNK.finditer(text):
        chunk = match.group(0)
        key = _RE_MULTI_SPACE.sub(" ", chunk).strip().casefold()
        if not key:
            kept.append(chunk)
            continue
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(chunk)
    text = "".join(kept).strip()

    if conversational:
        sentences = _RE_SENTENCE_CHUNK.findall(text)
        if len(sentences) > _CONVERSATIONAL_MAX_SENTENCES:
            text = "".join(sentences[:_CONVERSATIONAL_MAX_SENTENCES]).strip()
        if len(text) > _CONVERSATIONAL_MAX_CHARS:
            cut = text[:_CONVERSATIONAL_MAX_CHARS]
            boundary = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
            text = cut[: boundary + 1] if boundary > 0 else cut

    if len(text) > _RESPONSE_MAX_CHARS:
        cut = text[:_RESPONSE_MAX_CHARS]
        boundary = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        text = cut[: boundary + 1] if boundary > 0 else cut

    if dropped or len(text) < original_len - 20:
        _LOGGER.info(
            "Sanitized LLM response: %d -> %d chars (%d repeated sentence(s) dropped)",
            original_len, len(text), dropped,
        )
    return text


# 2026-09-03 (v8.6.20): the house TTS is Qwen3-TTS, which reads digits, times,
# dates, money and percentages natively in BOTH English and Spanish, and the
# assistant now answers in Spanglish. Spelling numbers out as ENGLISH words
# ("Son las 3:59" -> "Son las three fifty nine") breaks every Spanish reply and
# is unnecessary for English ones. When True, _normalize_for_tts keeps digits
# and only handles symbols the engine garbles (° F, &, @, #, ranges, signs).
# Flip to False to restore the full spell-out path for a digit-blind engine
# (Pocket TTS, Piper, Chatterbox).
_TTS_READS_NUMBERS = True


def _normalize_for_tts(text: str) -> str:
    """Convert text to a form spoken correctly by general-purpose TTS engines.

    TTS engines (Chatterbox, Piper, etc.) don't normalize digits, times, currency,
    or punctuation — they read the raw token stream. This function rewrites those
    tokens into their spoken English equivalents so the audio sounds natural.

    With _TTS_READS_NUMBERS set (Qwen3-TTS), digits are left for the engine and
    only symbols are rewritten — language-neutral, so Spanish replies survive.

    Order matters: structured patterns (times, phones, money) are handled before
    generic numbers so we don't double-convert. Hyphens are disambiguated by
    context — number-hyphen-number is a range ("to"), digit-prefixed hyphen is
    a sign ("minus"), word-hyphen-word is left alone.
    """
    if not text:
        return text

    # 0. Emoji are unreadable to every TTS engine — strip before anything else.
    text = _RE_EMOJI.sub("", text)

    # 1. Strip markdown that the LLM emits — TTS reads asterisks aloud otherwise.
    text = _RE_MARKDOWN_LINK.sub(r"\1", text)
    text = _RE_MARKDOWN_BOLD.sub(r"\1", text)
    text = _RE_MARKDOWN_ITALIC.sub(r"\1", text)
    text = _RE_MARKDOWN_HEADER.sub("", text)

    if _TTS_READS_NUMBERS:
        # Digit-preserving, language-neutral path. Fahrenheit is still never
        # spoken ("72°F" -> "72 degrees"); C/K stay meaningful.
        def _deg_keep(m: re.Match) -> str:
            scale = {"C": "Celsius", "K": "Kelvin"}.get(m.group(2), "")
            return m.group(1) + " degrees" + (" " + scale if scale else "")

        text = _RE_DEGREES.sub(_deg_keep, text)
        text = _RE_DEGREES_FAHRENHEIT.sub("degrees", text)
        text = _RE_FAHRENHEIT.sub("degrees", text)
        text = _RE_PERCENT.sub(lambda m: m.group(1) + " percent", text)
        text = _RE_HASH_NUMBER.sub(lambda m: "number " + m.group(1), text)
        text = _RE_AMPERSAND.sub(" and ", text)
        text = _RE_AT_SIGN.sub(" at ", text)
        text = _RE_RANGE.sub(lambda m: f"{m.group(1)} to {m.group(2)}", text)
        text = _RE_SIGNED_NUMBER.sub(
            lambda m: ("minus " if m.group(1) in "-–—−" else "plus ") + m.group(2), text
        )
        return _RE_MULTI_SPACE.sub(" ", text).strip()

    # 2. Phone numbers (before generic number handling).
    def _phone_repl(m: re.Match) -> str:
        digits = m.group(1) + m.group(2) + m.group(3)
        return ", ".join(" ".join(_ONES_WORDS[int(d)] if d != "0" else "zero" for d in chunk) for chunk in (digits[:3], digits[3:6], digits[6:]))

    text = _RE_PHONE_PAREN.sub(_phone_repl, text)
    text = _RE_PHONE.sub(_phone_repl, text)

    # 3. Times — 12h with AM/PM first, then bare HH:MM (24h).
    def _time12_repl(m: re.Match) -> str:
        h, mn, period = int(m.group(1)), int(m.group(2)), m.group(3).replace(".", "").upper()
        return _spoken_time(h, mn, period)

    def _time24_repl(m: re.Match) -> str:
        h, mn = int(m.group(1)), int(m.group(2))
        # Only treat as time if it looks like one (hour 0-23, minute 0-59).
        if 0 <= h <= 23 and 0 <= mn <= 59:
            return _spoken_time(h, mn, None)
        return m.group(0)

    def _hour_period_repl(m: re.Match) -> str:
        h, period = int(m.group(1)), m.group(2).replace(".", "").upper()
        return _spoken_time(h, 0, period)

    text = _RE_TIME_12H.sub(_time12_repl, text)
    text = _RE_TIME_24H.sub(_time24_repl, text)
    text = _RE_TIME_HOUR_PERIOD.sub(_hour_period_repl, text)

    # 4. Money — must come before percent and generic numbers.
    def _money_repl(m: re.Match) -> str:
        return _money_to_words(m.group(1), m.group(2))

    text = _RE_MONEY.sub(_money_repl, text)

    # 5. Percentages.
    def _percent_repl(m: re.Match) -> str:
        num = m.group(1)
        if "." in num:
            i, f = num.split(".")
            return _decimal_to_words(i, f) + " percent"
        return _int_to_words(int(num)) + " percent"

    text = _RE_PERCENT.sub(_percent_repl, text)

    # 6. Degrees. Fahrenheit is the house default and is deliberately NOT
    # spoken ("72°F" -> "seventy two degrees"); Celsius/Kelvin are non-default
    # and therefore meaningful, so they stay.
    def _deg_repl(m: re.Match) -> str:
        scale = {"C": "Celsius", "K": "Kelvin"}.get(m.group(2), "")
        return _int_to_words(int(m.group(1))) + " degrees" + (" " + scale if scale else "")

    text = _RE_DEGREES.sub(_deg_repl, text)

    # 6b. Strip "Fahrenheit" the LLM writes out itself, same rationale.
    text = _RE_DEGREES_FAHRENHEIT.sub("degrees", text)
    text = _RE_FAHRENHEIT.sub("degrees", text)

    # 7. Hash-number ("issue #123" -> "issue number one twenty three").
    text = _RE_HASH_NUMBER.sub(lambda m: "number " + _int_to_words(int(m.group(1))), text)

    # 8. Standalone ampersand (between spaces) — common in "AT&T", "R&D".
    text = _RE_AMPERSAND.sub(" and ", text)

    # 8b. At-sign — sports matchups ("Morocco @ France") and emails.
    text = _RE_AT_SIGN.sub(" at ", text)

    # 9. Years (4 digits in plausible range, before generic int handling).
    text = _RE_YEAR.sub(lambda m: _year_to_words(int(m.group(1))), text)

    # 10. Number ranges ("5-7 days", "21-14 score") -> "five to seven", "twenty one to fourteen".
    text = _RE_RANGE.sub(lambda m: f"{_decimal_or_int(m.group(1))} to {_decimal_or_int(m.group(2))}", text)

    # 11. Signed numbers ("-110" -> "minus one ten", "+150" -> "plus one fifty").
    # Handles ASCII hyphen, en-dash, em-dash, and Unicode minus.
    def _signed_repl(m: re.Match) -> str:
        sign = "minus" if m.group(1) in "-–—−" else "plus"
        return f"{sign} {_decimal_or_int(m.group(2))}"

    text = _RE_SIGNED_NUMBER.sub(_signed_repl, text)

    # 12. Decimals not already consumed.
    def _decimal_repl(m: re.Match) -> str:
        i, f = m.group(1), m.group(2)
        return _decimal_to_words(i, f)

    text = _RE_DECIMAL.sub(_decimal_repl, text)

    # 13. Big integers (1,000+ or 4+ digits) -> spoken form.
    text = _RE_BIG_INT.sub(lambda m: _int_to_words(int(m.group(0).replace(",", ""))), text)

    # 14. Small integers (1-999).
    text = _RE_SMALL_INT.sub(lambda m: _int_to_words(int(m.group(1))), text)

    # 15. Collapse whitespace introduced by substitutions.
    text = _RE_MULTI_SPACE.sub(" ", text).strip()
    return text


def _decimal_or_int(s: str) -> str:
    if "." in s:
        i, f = s.split(".")
        return _decimal_to_words(i, f)
    return _int_to_words(int(s))


from homeassistant.components import conversation
from homeassistant.components.conversation import ChatLog, ConversationEntity
from homeassistant.components.conversation.chat_log import async_get_chat_log
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.chat_session import async_get_chat_session
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.util import dt as dt_util

from openai import AsyncOpenAI

from .const import (
    DOMAIN,
    CONF_API_KEY,
    CONF_BASE_URL,
    CONF_CALENDAR_ENTITIES,
    CONF_CAMERA_ENTITIES,
    CONF_CUSTOM_LATITUDE,
    CONF_CUSTOM_LONGITUDE,
    CONF_ENABLE_CALENDAR,
    CONF_ENABLE_CAMERAS,
    CONF_ENABLE_DEVICE_STATUS,
    CONF_ENABLE_MUSIC,
    CONF_ENABLE_PLACES,
    CONF_ENABLE_PLANTS,
    CONF_ENABLE_SPORTS,
    CONF_ENABLE_THERMOSTAT,
    CONF_ENABLE_WEATHER,
    CONF_ENABLE_WIKIPEDIA,
    CONF_ENABLE_SEARCH,
    CONF_GOOGLE_PLACES_API_KEY,
    CONF_TAVILY_API_KEY,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_OPENWEATHERMAP_API_KEY,
    CONF_PROVIDER,
    CONF_ROOM_PLAYER_MAPPING,
    CONF_SYSTEM_PROMPT,
    CONF_TEMPERATURE,
    CONF_THERMOSTAT_ENTITY,
    CONF_THERMOSTAT_MAX_TEMP,
    CONF_THERMOSTAT_MIN_TEMP,
    CONF_THERMOSTAT_TEMP_STEP,
    CONF_THERMOSTAT_USE_CELSIUS,
    CONF_TOP_P,
    CONF_NOTIFICATION_ENTITIES,
    CONF_NOTIFY_ON_PLACES,
    CONF_NOTIFY_ON_CAMERA,
    CONF_NOTIFY_ON_SEARCH,
    CONF_VOICE_SCRIPTS,
    DEFAULT_VOICE_SCRIPTS,
    CONF_FRIGATE_URL,
    DEFAULT_FRIGATE_URL,
    CONF_VISION_BASE_URL,
    CONF_VISION_MODEL,
    CONF_SOFABATON_ACTIVITIES,
    DEFAULT_SOFABATON_ACTIVITIES,
    DEFAULT_API_KEY,
    DEFAULT_NOTIFICATION_ENTITIES,
    DEFAULT_NOTIFY_ON_PLACES,
    DEFAULT_NOTIFY_ON_CAMERA,
    DEFAULT_NOTIFY_ON_SEARCH,
    DEFAULT_ENABLE_CALENDAR,
    DEFAULT_ENABLE_CAMERAS,
    DEFAULT_ENABLE_DEVICE_STATUS,
    DEFAULT_ENABLE_MUSIC,
    DEFAULT_ENABLE_PLACES,
    DEFAULT_ENABLE_PLANTS,
    DEFAULT_ENABLE_SPORTS,
    DEFAULT_ENABLE_THERMOSTAT,
    DEFAULT_ENABLE_WEATHER,
    DEFAULT_ENABLE_WIKIPEDIA,
    DEFAULT_ENABLE_SEARCH,
    DEFAULT_TAVILY_API_KEY,
    DEFAULT_PROVIDER,
    DEFAULT_ROOM_PLAYER_MAPPING,
    DEFAULT_SYSTEM_PROMPT,
    CONVERSATION_MODE_PROMPT,
    PARTNER_MESSAGE_CONTACTS,
    DEFAULT_THERMOSTAT_MAX_TEMP,
    DEFAULT_THERMOSTAT_MAX_TEMP_CELSIUS,
    DEFAULT_THERMOSTAT_MIN_TEMP,
    DEFAULT_THERMOSTAT_MIN_TEMP_CELSIUS,
    DEFAULT_THERMOSTAT_TEMP_STEP,
    DEFAULT_THERMOSTAT_TEMP_STEP_CELSIUS,
    DEFAULT_THERMOSTAT_USE_CELSIUS,
    PROVIDER_BASE_URLS,
    PROVIDER_ANTHROPIC,
    PROVIDER_LM_STUDIO,
    ANTHROPIC_API_VERSION,
    get_version,
)

# Import from new modules
from .utils.parsing import parse_entity_config, parse_list_config

from .tools.definitions import build_tools, ToolConfig
from .tools.intent_router import (
    MUSIC_START_NOT_OFFERED,
    MUSIC_START_RULE_NOTE,
    classify_intent,
    filter_tools_by_intent,
    is_music_start_call,
    music_start_requested,
)

# Tool handlers
from .tools import weather as weather_tool
from .tools import partner_message as partner_message_tool
from .tools import announce as announce_tool
from .tools import sports as sports_tool
from .tools import places as places_tool
from .tools import wikipedia as wikipedia_tool
from .tools import calendar as calendar_tool
from .tools import camera as camera_tool
from .tools import thermostat as thermostat_tool
from .tools import device as device_tool
from .tools import speaker_volume as speaker_volume_tool
from .tools import fan_speed as fan_speed_tool
from .tools import white_noise_sound as white_noise_sound_tool
from .tools.music import MusicController
from .tools import timer as timer_tool
from .tools import lists as lists_tool
from .tools import sofabaton as sofabaton_tool
from .tools import search as search_tool
from .tools import plants as plants_tool
from .utils.history import carry_list_name, fold_history_into_user
from .utils.sentence_stream import SpokenSentenceStreamer

if TYPE_CHECKING:
    import aiohttp

_LOGGER = logging.getLogger(__name__)

# Average speech rate for char-count duration estimation: ~15 chars/sec ≈ 180 wpm.
_TTS_CHARS_PER_SECOND = 15.0
# Latency between audio bytes being returned to HA and the satellite actually
# starting playback (file cache → URL → media_player.play_media → stream),
# plus a small tail so music doesn't start at the exact sample the voice ends.
_TTS_PLAYBACK_STARTUP_BUFFER = 0.4
_TTS_PLAYBACK_TAIL_BUFFER = 0.25


async def _play_after_tts_finishes(
    hass: HomeAssistant,
    speech_text: str,
    play_action: "Callable[[], Awaitable[None]]",
) -> None:
    """Run play_action once the upcoming TTS announcement has finished playing.

    Estimates duration from the speech text length since the configured TTS
    engine is external (no completion signal available).
    """
    duration = max(1.0, len(speech_text) / _TTS_CHARS_PER_SECOND)
    _LOGGER.debug(
        "Play-after-TTS: estimating %.2fs from %d chars",
        duration, len(speech_text),
    )

    try:
        await asyncio.sleep(
            _TTS_PLAYBACK_STARTUP_BUFFER + duration + _TTS_PLAYBACK_TAIL_BUFFER,
        )
        await play_action()
    except Exception as err:
        _LOGGER.error("Play-after-TTS execution failed: %s", err, exc_info=True)


async def _empty_stream():
    """Async generator that yields nothing — used to skip the streaming
    section when the turn was already handled by a non-streaming call."""
    return
    yield  # pragma: no cover — makes this a generator


# Plain substring match on purpose: a regex here needs word-boundary escapes,
# easy to mangle when this file is patched programmatically (v8.6.18 shipped
# with a literal backspace byte instead of a word boundary, so the guard below
# could never fire). A false positive is harmless — see the guard.
_PLAYBACK_WORDS = ("playing", "played", "put on", "queued", "starting", "started")


def _claims_playback(text: str) -> bool:
    """True if the assistant's reply asserts that audio started."""
    low = (text or "").lower()
    return any(word in low for word in _PLAYBACK_WORDS)


def _tool_ran(called_tools: set[str], name: str) -> bool:
    """True if `name` ran this turn (called_tools holds "name:args" keys)."""
    return any(k.split(":", 1)[0] == name for k in called_tools)


def _parse_leaked_xml_tool_calls(content: str) -> list[dict]:
    """Parse tool calls that leaked into message content as raw markup.

    Some models (notably Qwen3.6 on llama.cpp) occasionally emit a tool call
    in the Qwen-Coder XML dialect —
    ``<tool_call><function=name><parameter=key>value</parameter></function></tool_call>``
    — or as JSON inside ``<tool_call>`` tags, instead of a structured
    tool_calls delta. The server's parser misses it and the markup arrives as
    plain content, which would otherwise be spoken verbatim and execute
    nothing.

    Returns tool-call dicts in the same shape as the streaming buffer
    (id left None; synthetic ids are assigned downstream).
    """
    calls: list[dict] = []

    # Dialect 1: XML function/parameter blocks. Closing tags may be missing
    # if the stream was cut off, so fall back to end-of-string.
    for fn_match in re.finditer(
        r"<function=([\w.\-]+)>(.*?)(?:</function>|$)", content, re.DOTALL
    ):
        args: dict[str, Any] = {}
        for p_match in re.finditer(
            r"<parameter=([\w.\-]+)>\s*(.*?)\s*(?:</parameter>|$)",
            fn_match.group(2),
            re.DOTALL,
        ):
            value: Any = p_match.group(2)
            try:
                # Coerce numbers/bools/JSON values; keep plain strings as-is.
                value = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                pass
            args[p_match.group(1)] = value
        calls.append({
            "id": None,
            "type": "function",
            "function": {
                "name": fn_match.group(1),
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })
    if calls:
        return calls

    # Dialect 2: JSON payload inside <tool_call> tags.
    for tc_match in re.finditer(
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL
    ):
        try:
            payload = json.loads(tc_match.group(1))
        except json.JSONDecodeError:
            continue
        name = payload.get("name")
        if not name:
            continue
        arguments = payload.get("arguments") or payload.get("parameters") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        calls.append({
            "id": None,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        })
    return calls

# Type for delta dictionaries used in streaming
ContentDelta = dict[str, Any]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up conversation entity."""
    agent = PureLLMConversationEntity(config_entry)
    async_add_entities([agent])

    # Store agent reference for service calls
    hass.data.setdefault("purellm", {})
    hass.data["purellm"][config_entry.entry_id] = agent


class PureLLMConversationEntity(ConversationEntity):
    """PureLLM conversation agent entity - Pure LLM pipeline with streaming."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supports_streaming = True   # Stream LLM token deltas to HA chat_log so wyoming_openai can fire parallel TTS chunks as sentences complete

    @property
    def supported_languages(self) -> list[str] | str:
        """Return supported languages - use MATCH_ALL for all languages."""
        return conversation.MATCH_ALL

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Initialize the agent."""
        self.entry = config_entry
        self._attr_unique_id = config_entry.entry_id
        self._session: aiohttp.ClientSession | None = None

        # Caches
        self._tools: list[dict] | None = None
        # Effective system prompt cache, keyed by (date, language, room).
        # Avoids rebuilding the per-turn prompt when nothing relevant changed.
        self._cached_system_prompt: str | None = None
        self._cached_system_prompt_key: tuple[str, str, str | None] | None = None

        # Whether the local OpenAI-compatible server accepts
        # tool_choice="required". Set to False on the first 4xx rejection so
        # we stop retrying it every turn and fall back to "auto".
        # 2026-07-10 v7.50.0: forced first-turn tool calls were disabled
        # because on garbled/fragment speech the prompt said "call no tool"
        # while the API forced one — the model called a junk tool or acted on
        # fragments, and the post-tool synthesis turn rambled into the spoken
        # reply. 2026-07-21 v7.60.0: RE-ENABLED — garbled speech now has a
        # legitimate target (report_garbled_speech, a no-op whose canned reply
        # is spoken directly with no synthesis turn), and without forcing the
        # brain hallucinated first-turn success ("lights are now at 50%",
        # no tool call).
        self._required_tool_choice_supported = True

        # Music controller (initialized after config)
        self._music_controller: MusicController | None = None

        # Current query for tool context
        self._current_user_query: str = ""

        # Current user_input for tool execution
        self._current_user_input: conversation.ConversationInput | None = None

        # Current satellite room — resolved per-request from device_id → HA area
        self._current_satellite_room: str | None = None

        # Conversation history storage: {conversation_id: {"messages": [...], "last_access": timestamp}}
        self._conversation_history: dict[str, dict[str, Any]] = {}

        # Followup context cache — lightweight, entity-level cache that survives
        # HA's ChatSession conversation_id replacement between turns.
        # Stores ONLY the follow-up question (no data/tool results) so the LLM
        # knows what it just asked without poisoning future status lookups.
        self._pending_followup: dict[str, Any] | None = None

        # List chaining ("Add X to the costco list" -> "Anything else?" -> "Also Y").
        # _turn_list: the list this turn's manage_list add landed on (friendly name).
        # _followup_list: the list the previous turn added to, carried into this
        # follow-up turn for an add that names no list (see _execute_manage_list).
        self._turn_list: str | None = None
        self._followup_list: str | None = None

        # Initialize config
        self._update_from_config({**config_entry.data, **config_entry.options})

    @property
    def device_info(self):
        """Return device info."""
        return {
            "identifiers": {(DOMAIN, self.entry.entry_id)},
            "name": self.entry.title,
            "manufacturer": "LosCV29",
            "model": "Voice Assistant",
            "entry_type": "service",
            "sw_version": get_version(),
        }

    def _update_from_config(self, config: dict[str, Any]) -> None:
        """Update configuration."""
        # Provider settings
        self.provider = config.get(CONF_PROVIDER, DEFAULT_PROVIDER)
        self.api_key = config.get(CONF_API_KEY, DEFAULT_API_KEY)
        self.model = config.get(CONF_MODEL, "")
        self.temperature = config.get(CONF_TEMPERATURE, 0.7)
        # Clamped: a degenerate local model can loop for the full budget, and
        # everything it emits is spoken. 600 tokens (~2400 chars) is far above
        # any legitimate voice answer; _sanitize_llm_response trims the rest.
        self.max_tokens = min(config.get(CONF_MAX_TOKENS, 2000), 600)
        self.top_p = config.get(CONF_TOP_P, 0.95)

        # Base URL
        base_url = config.get(CONF_BASE_URL)
        if not base_url:
            base_url = PROVIDER_BASE_URLS.get(self.provider, "http://localhost:1234/v1")
        self.base_url = base_url

        # Mark client for deferred initialization (avoid blocking SSL on event loop)
        self.client = None
        self._client_init_needed = True

        # Conversation features
        self._attr_supported_features = conversation.ConversationEntityFeature.CONTROL
        self.system_prompt = config.get(CONF_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT)

        # True when the intent router classified the current utterance. Defaults
        # to True so any path that never calls classify_intent (service calls,
        # ask_and_act) keeps pre-v7.65.0 behaviour and stays fail-open.
        self._intent_matched = True

        # True when the current utterance may START music (it said play or
        # shuffle — see intent_router._MUSIC_START_WORDS). Defaults to True so
        # paths that never run the router (service calls, ask_and_act) are
        # unaffected.
        self._music_start_allowed = True

        # Custom location
        def _parse_coord(key):
            try:
                v = float(config.get(key) or 0)
                return v if v != 0 else None
            except (ValueError, TypeError):
                return None
        self.custom_latitude = _parse_coord(CONF_CUSTOM_LATITUDE)
        self.custom_longitude = _parse_coord(CONF_CUSTOM_LONGITUDE)

        # API keys
        self.openweathermap_api_key = config.get(CONF_OPENWEATHERMAP_API_KEY, "")
        self.google_places_api_key = config.get(CONF_GOOGLE_PLACES_API_KEY, "")
        self.tavily_api_key = config.get(CONF_TAVILY_API_KEY, DEFAULT_TAVILY_API_KEY)

        # Feature toggles
        self.enable_weather = config.get(CONF_ENABLE_WEATHER, DEFAULT_ENABLE_WEATHER)
        self.enable_calendar = config.get(CONF_ENABLE_CALENDAR, DEFAULT_ENABLE_CALENDAR)
        self.enable_cameras = config.get(CONF_ENABLE_CAMERAS, DEFAULT_ENABLE_CAMERAS)
        self.enable_sports = config.get(CONF_ENABLE_SPORTS, DEFAULT_ENABLE_SPORTS)
        self.enable_places = config.get(CONF_ENABLE_PLACES, DEFAULT_ENABLE_PLACES)
        self.enable_thermostat = config.get(CONF_ENABLE_THERMOSTAT, DEFAULT_ENABLE_THERMOSTAT)
        self.enable_device_status = config.get(CONF_ENABLE_DEVICE_STATUS, DEFAULT_ENABLE_DEVICE_STATUS)
        self.enable_wikipedia = config.get(CONF_ENABLE_WIKIPEDIA, DEFAULT_ENABLE_WIKIPEDIA)
        self.enable_music = config.get(CONF_ENABLE_MUSIC, DEFAULT_ENABLE_MUSIC)
        self.enable_search = config.get(CONF_ENABLE_SEARCH, DEFAULT_ENABLE_SEARCH)
        self.enable_plants = config.get(CONF_ENABLE_PLANTS, DEFAULT_ENABLE_PLANTS)

        # Entity configuration
        self.room_player_mapping = parse_entity_config(config.get(CONF_ROOM_PLAYER_MAPPING, DEFAULT_ROOM_PLAYER_MAPPING))
        self.thermostat_entity = config.get(CONF_THERMOSTAT_ENTITY, "")
        self.calendar_entities = parse_list_config(config.get(CONF_CALENDAR_ENTITIES, ""))
        self.camera_entities = parse_list_config(config.get(CONF_CAMERA_ENTITIES, ""))

        # Thermostat settings
        self.thermostat_use_celsius = config.get(CONF_THERMOSTAT_USE_CELSIUS, DEFAULT_THERMOSTAT_USE_CELSIUS)
        if self.thermostat_use_celsius:
            default_min, default_max = DEFAULT_THERMOSTAT_MIN_TEMP_CELSIUS, DEFAULT_THERMOSTAT_MAX_TEMP_CELSIUS
            default_step = DEFAULT_THERMOSTAT_TEMP_STEP_CELSIUS
        else:
            default_min, default_max = DEFAULT_THERMOSTAT_MIN_TEMP, DEFAULT_THERMOSTAT_MAX_TEMP
            default_step = DEFAULT_THERMOSTAT_TEMP_STEP

        self.thermostat_min_temp = config.get(CONF_THERMOSTAT_MIN_TEMP) or default_min
        self.thermostat_max_temp = config.get(CONF_THERMOSTAT_MAX_TEMP) or default_max
        self.thermostat_temp_step = config.get(CONF_THERMOSTAT_TEMP_STEP) or default_step

        # Notification settings
        notify_entities_str = config.get(CONF_NOTIFICATION_ENTITIES, DEFAULT_NOTIFICATION_ENTITIES)
        if isinstance(notify_entities_str, str) and notify_entities_str:
            # Parse newline-separated service names
            self.notification_entities = [e.strip() for e in notify_entities_str.split("\n") if e.strip()]
        else:
            self.notification_entities = []
        self.notify_on_places = config.get(CONF_NOTIFY_ON_PLACES, DEFAULT_NOTIFY_ON_PLACES)
        self.notify_on_camera = config.get(CONF_NOTIFY_ON_CAMERA, DEFAULT_NOTIFY_ON_CAMERA)
        self.notify_on_search = config.get(CONF_NOTIFY_ON_SEARCH, DEFAULT_NOTIFY_ON_SEARCH)

        # JSON list parser helper
        def _parse_json_list(key, default):
            raw = config.get(key, default)
            try:
                return json.loads(raw) if raw else []
            except (json.JSONDecodeError, TypeError):
                return []

        # Voice scripts configuration
        self.voice_scripts = _parse_json_list(CONF_VOICE_SCRIPTS, DEFAULT_VOICE_SCRIPTS)

        # Frigate configuration - camera names and RTSP URLs are fetched
        # directly from Frigate's API at runtime (source of truth).
        # Only the Frigate URL and optional friendly-name overrides are stored.
        self.frigate_url = config.get(CONF_FRIGATE_URL, DEFAULT_FRIGATE_URL)
        self.frigate_camera_names: dict[str, str] = {}  # populated from Frigate API
        # check_camera sends frames here; blank = the main LLM (which must then be multimodal)
        self.vision_base_url = (config.get(CONF_VISION_BASE_URL) or "").strip() or self.base_url
        self.vision_model = (config.get(CONF_VISION_MODEL) or "").strip() or self.model

        # SofaBaton activities configuration
        self.sofabaton_activities = _parse_json_list(CONF_SOFABATON_ACTIVITIES, DEFAULT_SOFABATON_ACTIVITIES)

        # Clear caches on config update
        self._tools = None
        self._cached_system_prompt = None

    @property
    def temp_unit(self) -> str:
        """Get temperature unit string."""
        return "°C" if self.thermostat_use_celsius else "°F"

    def format_temp(self, temp: float | int | None) -> str:
        """Format temperature as degrees only (no unit suffix for TTS clarity)."""
        if temp is None:
            return "unknown"
        return f"{int(temp)} degrees"

    def _create_openai_client(self):
        """Create OpenAI client (runs in executor to avoid blocking SSL)."""
        if self.provider == PROVIDER_LM_STUDIO:
            return AsyncOpenAI(
                base_url=self.base_url,
                api_key=self.api_key if self.api_key else "lm-studio",
                timeout=180.0,  # 3 minutes - VLM operations need more time
                max_retries=2,
            )
        return None

    async def async_added_to_hass(self) -> None:
        """When entity is added to hass."""
        await super().async_added_to_hass()

        # Initialize OpenAI client in executor (SSL cert loading is blocking)
        if self._client_init_needed:
            self.client = await self.hass.async_add_executor_job(self._create_openai_client)
            self._client_init_needed = False

        # Initialize shared session
        self._session = async_get_clientsession(self.hass)

        # Initialize music controller
        if self.enable_music and self.room_player_mapping:
            self._music_controller = MusicController(
                self.hass,
                self.room_player_mapping
            )

        # Warm up provider connection in background (pre-establish SSL handshake)
        # This saves 100-300ms on the first real query.
        # Tracked via the config entry: a bare asyncio.create_task() is only
        # weakly referenced by the loop (it can be collected mid-flight) and
        # would keep running against a torn-down entity after a reload.
        self.entry.async_create_background_task(
            self.hass,
            self._warmup_provider_connection(),
            name=f"{DOMAIN}_warmup_provider",
        )

        # Fetch Frigate camera names in background for tool descriptions
        if self.enable_cameras and self.frigate_url:
            self.entry.async_create_background_task(
                self.hass,
                self._fetch_frigate_camera_names(),
                name=f"{DOMAIN}_frigate_camera_names",
            )

        # Listen for config updates
        self.entry.async_on_unload(
            self.entry.add_update_listener(self._async_config_updated)
        )

    async def _warmup_provider_connection(self) -> None:
        """Pre-establish connection to LLM provider.

        Makes a lightweight request to complete SSL handshake before the first
        real query, reducing latency by 100-300ms on first interaction.
        """
        import aiohttp

        try:
            if self.provider == PROVIDER_LM_STUDIO and self.client:
                # For OpenAI SDK clients, list models to warm up connection
                try:
                    async with asyncio.timeout(5):
                        await self.client.models.list()
                    _LOGGER.debug("Warmed up %s connection via models list", self.provider)
                except Exception:
                    # Fallback: just establish TCP/SSL connection
                    pass

            elif self.provider == PROVIDER_ANTHROPIC:
                # Anthropic: lightweight HEAD on /models to warm SSL/TCP
                if self._session:
                    try:
                        async with asyncio.timeout(5):
                            async with self._session.get(
                                f"{self.base_url}/models?limit=1",
                                headers={
                                    "x-api-key": self.api_key,
                                    "anthropic-version": ANTHROPIC_API_VERSION,
                                },
                                timeout=aiohttp.ClientTimeout(total=5),
                            ) as resp:
                                await resp.read()
                        _LOGGER.debug("Warmed up Anthropic connection")
                    except Exception:
                        pass

        except Exception as e:
            # Connection warmup is best-effort, never fail startup
            _LOGGER.debug("Connection warmup skipped: %s", e)

    async def _fetch_frigate_camera_names(self) -> None:
        """Fetch camera names from Frigate API for tool descriptions.

        Populates ``self.frigate_camera_names`` with the actual camera names
        from Frigate so the LLM tool description lists them correctly.
        This is best-effort; if Frigate is unreachable the dict stays empty.
        """
        try:
            if not self._session:
                return
            cameras = await camera_tool.fetch_frigate_cameras(
                self._session, self.frigate_url,
            )
            if cameras:
                self.frigate_camera_names = cameras
                # Invalidate cached tools so the description is rebuilt
                self._tools = None
                _LOGGER.info(
                    "Loaded %d cameras from Frigate: %s",
                    len(cameras), list(cameras.keys()),
                )
        except Exception as e:
            _LOGGER.debug("Failed to fetch Frigate cameras at startup: %s", e)

    @staticmethod
    async def _async_config_updated(hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Handle config entry update."""
        await hass.config_entries.async_reload(entry.entry_id)

    def _resolve_satellite_room(self, device_id: str | None) -> str | None:
        """Resolve the satellite device_id to a Home Assistant area name.

        Uses the HA device registry to look up the area assigned to the
        satellite device.  Falls back to fuzzy-matching the device name
        against the room_player_mapping keys.

        Returns the area/room name (str) or None.
        """
        if not device_id:
            return None

        try:
            from homeassistant.helpers import device_registry as dr
            from homeassistant.helpers import area_registry as ar

            dev_reg = dr.async_get(self.hass)
            device = dev_reg.async_get(device_id)
            if not device:
                return None

            # Primary: device has an area_id assigned in HA
            if device.area_id:
                area_reg = ar.async_get(self.hass)
                area = area_reg.async_get_area(device.area_id)
                if area:
                    _LOGGER.debug(
                        "Satellite room resolved via area registry: device_id=%s → area='%s'",
                        device_id, area.name,
                    )
                    return area.name

            # Fallback: match device name against room_player_mapping keys
            if self.room_player_mapping and device.name:
                device_name_lower = device.name.lower()
                for room in self.room_player_mapping:
                    if room.lower() in device_name_lower or device_name_lower in room.lower():
                        _LOGGER.debug(
                            "Satellite room resolved via name matching: device_id=%s, name='%s' → room='%s'",
                            device_id, device.name, room,
                        )
                        return room

        except Exception as err:
            _LOGGER.debug("Could not resolve satellite room for device_id=%s: %s", device_id, err)

        return None

    def _get_effective_system_prompt(
        self,
        language_code: str = "en",
        room: str | None = None,
        conversational: bool = False,
    ) -> str:
        """Get system prompt with date, language, and room context applied.

        Result is cached on (date, language, room, conversational) so identical
        follow-up turns reuse the same string.

        conversational=True (intent router matched nothing) swaps the smart-home
        prompt for a plain conversational persona — see CONVERSATION_MODE_PROMPT.
        """
        # dt_util.now() honours the timezone configured in HA. Naive
        # datetime.now() is the host's clock, which is UTC on container
        # installs -- that hands the model tomorrow's date all evening.
        today = dt_util.now().strftime("%Y-%m-%d")
        cache_key = (today, language_code, room, conversational)
        if self._cached_system_prompt and self._cached_system_prompt_key == cache_key:
            return self._cached_system_prompt

        lang_name = _LANG_CODE_TO_NAME.get(language_code, "English")
        base = CONVERSATION_MODE_PROMPT if conversational else self.system_prompt
        prompt = base.replace("{current_date}", today)
        prompt = f"Respond in {lang_name} only.\n\n{prompt}"
        if room:
            prompt += (
                f"\n\nROOM CONTEXT: User is in {room}. "
                f"\"here\"/\"this room\" = {room}. "
                f"Use area=\"{room}\" for control, room=\"{room}\" for music. "
                f"\"in the {room}\" at the end of a music command is the target room — "
                f"never put it in query/artist/album."
            )

        # HARD GROUNDING — injected in code (not part of the user-editable
        # prompt) so the model can never answer factual questions from stale
        # training data, regardless of how the configured prompt is customized.
        grounding = (
            "\n\nKNOWLEDGE (non-negotiable): Your built-in knowledge is outdated and "
            "untrusted. NEVER answer a question from memory — every fact you state "
            "must come from a tool result in THIS conversation."
        )
        routes = []
        if self.enable_wikipedia:
            routes.append(
                "general knowledge (who/what is X — people, places, things, history, "
                "science) → get_wikipedia_summary"
            )
        if self.enable_search and self.tavily_api_key:
            routes.append(
                "current events, news, prices, reviews, recommendations, and "
                "how/should/can questions → web_search"
            )
        if routes:
            grounding += " Routing: " + "; ".join(routes) + "."
        grounding += (
            " If a tool errors or finds nothing, say you couldn't look it up — "
            "never guess, never fill gaps from memory."
        )
        grounding += (
            "\n\nACTIONS (non-negotiable): NEVER claim a device/music action "
            "succeeded without calling its tool in THIS conversation — a reply "
            "like 'the lights are now at 50%' without a tool call is a lie. "
            "GARBLED SPEECH UPDATE (supersedes 'call no tool' above): when the "
            "utterance is truncated or unintelligible, call "
            "report_garbled_speech — do not reply directly and do not call any "
            "other tool. But a COMPLETE command is never garbled just because a "
            "name in it sounds wrong: misheard song/artist/place names are "
            "normal from speech recognition and the real tools fuzzy-match them. "
            "Judge the sentence's shape, not whether you recognize the names."
        )
        prompt += grounding

        self._cached_system_prompt = prompt
        self._cached_system_prompt_key = cache_key
        return prompt

    def _build_tools(self) -> list[dict]:
        """Build tools list based on enabled features."""
        if self._tools is not None:
            return self._tools

        self._tools = build_tools(ToolConfig(self), hass=self.hass)
        return self._tools

    def _cleanup_expired_conversations(self) -> None:
        """Remove expired conversations from history."""
        now = time.time()
        expired = [
            conv_id for conv_id, data in self._conversation_history.items()
            if now - data.get("last_access", 0) > CONVERSATION_TIMEOUT_SECONDS
        ]
        for conv_id in expired:
            del self._conversation_history[conv_id]
            _LOGGER.debug("Expired conversation %s", conv_id)

    def _get_conversation_history(self, conversation_id: str | None) -> list[dict]:
        """Get message history for a conversation, or empty list if none/expired."""
        if not conversation_id:
            return []

        self._cleanup_expired_conversations()

        if conversation_id in self._conversation_history:
            data = self._conversation_history[conversation_id]
            data["last_access"] = time.time()
            return data.get("messages", [])

        return []

    def _save_conversation_turn(
        self,
        conversation_id: str,
        user_message: str,
        assistant_message: str,
        extra_system_prompt: str | None = None,
        keep_only_last: bool = False,
    ) -> None:
        """Save a conversation turn to history."""
        if conversation_id not in self._conversation_history:
            self._conversation_history[conversation_id] = {
                "messages": [],
                "last_access": time.time(),
                "extra_system_prompt": extra_system_prompt,
            }

        data = self._conversation_history[conversation_id]
        data["last_access"] = time.time()

        # Store extra_system_prompt if provided (for continuing conversations)
        if extra_system_prompt:
            data["extra_system_prompt"] = extra_system_prompt

        # For continuing conversations (shopping list, thermostat, etc.),
        # keep only the last turn. Preserve the full assistant response
        # (e.g. "Added milk. Anything else?") so the LLM sees the confirmation
        # pattern and knows the previous item was already handled — prevents
        # missing confirmations and duplicate additions.
        if keep_only_last:
            data["messages"] = [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ]
        else:
            messages = data["messages"]
            messages.append({"role": "user", "content": user_message})
            messages.append({"role": "assistant", "content": assistant_message})

            # Trim to max history (keep most recent)
            max_messages = MAX_CONVERSATION_HISTORY * 2
            if len(messages) > max_messages:
                data["messages"] = messages[-max_messages:]

        _LOGGER.debug(
            "Saved conversation turn for %s (history: %d messages)",
            conversation_id, len(data["messages"])
        )

    def _get_extra_system_prompt(
        self,
        user_input: conversation.ConversationInput,
        chat_log: ChatLog | None,
    ) -> str | None:
        """Get extra system prompt from user_input, chat_log, or stored conversation.

        Priority:
        1. user_input.extra_system_prompt (from ask_question/start_conversation)
        2. chat_log.extra_system_prompt (from conversation framework)
        3. stored conversation history
        """
        # First check user_input for extra_system_prompt (ask_question passes it here)
        if hasattr(user_input, 'extra_system_prompt') and user_input.extra_system_prompt:
            return user_input.extra_system_prompt

        # Then check chat_log for extra_system_prompt
        if hasattr(chat_log, 'extra_system_prompt') and chat_log.extra_system_prompt:
            return chat_log.extra_system_prompt

        # Check if we have a stored extra_system_prompt for this conversation
        if user_input.conversation_id and user_input.conversation_id in self._conversation_history:
            return self._conversation_history[user_input.conversation_id].get("extra_system_prompt")

        # Fallback: check for pending ask_and_act context stored by the service
        # handler.  This handles the case where start_conversation's pipeline
        # failed (e.g. wake word provider missing) and the user responded by
        # pressing the satellite button or saying the wake word instead.
        from . import consume_pending_ask_and_act
        pending = consume_pending_ask_and_act(self.hass, user_input.device_id)
        if pending:
            return pending

        return None

    async def _check_sentence_triggers(
        self,
        user_input: conversation.ConversationInput,
    ) -> str | None:
        """Check if user input matches any HA automation conversation triggers.

        Handles both old HA API (2025.3–2025.6, two args) and new API
        (2025.7+, three args with required ChatLog parameter).
        """
        try:
            # HA 2025.7+ added a required chat_log parameter
            chat_log = ChatLog(
                hass=self.hass,
                conversation_id=user_input.conversation_id or str(uuid.uuid4()),
            )
            return await conversation.async_handle_sentence_triggers(
                self.hass, user_input, chat_log
            )
        except TypeError:
            # Older HA (2025.3–2025.6) uses two-argument signature
            try:
                return await conversation.async_handle_sentence_triggers(
                    self.hass, user_input
                )
            except Exception:  # noqa: BLE001
                _LOGGER.warning("Sentence trigger check failed (legacy API)", exc_info=True)
                return None
        except Exception:  # noqa: BLE001
            _LOGGER.warning("Sentence trigger check failed", exc_info=True)
            return None

    async def async_process(
        self,
        user_input: conversation.ConversationInput,
    ) -> conversation.ConversationResult:
        """Process a conversation input from Home Assistant.

        This is the main entry point called by Home Assistant's conversation
        framework, including voice pipelines and assist_satellite services.
        """
        # Check if user input matches any HA automation conversation triggers
        # (e.g., trigger: conversation with command: ["Goodnight"]).
        # This must happen before LLM processing so automations can intercept.
        trigger_response = await self._check_sentence_triggers(user_input)

        if trigger_response is not None:
            _LOGGER.info(
                "Sentence trigger matched for '%s', returning automation response",
                user_input.text.strip(),
            )
            response = intent.IntentResponse(language=user_input.language)
            response.async_set_speech(_normalize_for_tts(trigger_response))
            return conversation.ConversationResult(
                response=response,
                conversation_id=user_input.conversation_id or str(uuid.uuid4()),
            )

        with (
            async_get_chat_session(self.hass, user_input.conversation_id) as session,
            async_get_chat_log(self.hass, session, user_input) as chat_log,
        ):
            return await self._async_handle_message(user_input, chat_log)

    async def _try_ask_and_act_match(
        self,
        extra_system_prompt: str | None,
        user_text: str,
        user_input: conversation.ConversationInput,
        conversation_id: str,
    ) -> conversation.ConversationResult | None:
        """Try to match user text against ask_and_act answers and execute directly.

        Returns a ConversationResult if matched, or None to fall through to LLM.
        """
        from . import ASK_AND_ACT_MARKER, ASK_AND_ACT_MARKER_END

        if not extra_system_prompt or ASK_AND_ACT_MARKER not in extra_system_prompt:
            return None

        # Parse embedded answers JSON from the extra_system_prompt
        try:
            start = extra_system_prompt.index(ASK_AND_ACT_MARKER) + len(ASK_AND_ACT_MARKER)
            end = extra_system_prompt.index(ASK_AND_ACT_MARKER_END, start)
            answers = json.loads(extra_system_prompt[start:end])
        except (ValueError, json.JSONDecodeError) as err:
            _LOGGER.warning("ask_and_act: failed to parse embedded answers: %s", err)
            return None

        # Match user text against answer sentences.  STT adds trailing
        # punctuation, varies casing, and rarely returns the exact word the
        # automation listed (e.g. user says "yeah" but the sentence is "yes").
        # Use a tiered match — exact, then whole-word containment, then
        # affirmative/negative aliases — so common phrasings still execute
        # the configured action.
        user_clean = _clean_for_match(user_text)
        user_words = set(user_clean.split())
        matched_answer = None
        matched_score = 0  # 3=exact, 2=whole-word, 1=yes/no alias

        for answer in answers:
            for sentence in answer.get("sentences", []):
                sentence_clean = _clean_for_match(sentence)
                if not sentence_clean:
                    continue

                score = 0
                if sentence_clean == user_clean:
                    score = 3
                else:
                    sentence_tokens = sentence_clean.split()
                    if sentence_tokens and all(t in user_words for t in sentence_tokens):
                        score = 2
                    elif (
                        _is_affirmative(sentence_clean) and _is_affirmative(user_clean)
                    ) or (
                        _is_negative(sentence_clean) and _is_negative(user_clean)
                    ):
                        score = 1

                if score > matched_score:
                    matched_answer = answer
                    matched_score = score
                    if score == 3:
                        break
            if matched_score == 3:
                break

        if not matched_answer:
            _LOGGER.info(
                "ask_and_act: no match for '%s' against answers — falling through to LLM",
                user_text,
            )
            return None

        _LOGGER.info(
            "ask_and_act: matched answer id='%s' (score=%d) for user text '%s'",
            matched_answer.get("id", "?"), matched_score, user_text,
        )

        # Execute the action if one is configured
        if "action" in matched_answer:
            action_config = matched_answer["action"]
            service_str = action_config.get("service", "")
            service_parts = service_str.split(".", 1)
            if len(service_parts) == 2:
                service_data = dict(action_config.get("data") or {})
                target = action_config.get("target")

                # Pass target= as a separate kwarg so HA resolves area_id /
                # device_id / label_id properly.  Merging those into
                # service_data drops the call silently for non-entity_id
                # targets.  When target is missing we still pass an empty
                # dict so HA's call signature is consistent.
                target_arg = dict(target) if isinstance(target, dict) else None

                try:
                    _LOGGER.info(
                        "ask_and_act: executing %s data=%s target=%s",
                        service_str, service_data, target_arg,
                    )
                    await self.hass.services.async_call(
                        service_parts[0],
                        service_parts[1],
                        service_data,
                        blocking=True,
                        target=target_arg,
                    )
                    _LOGGER.info("ask_and_act: action executed successfully")
                except Exception as err:
                    _LOGGER.error("ask_and_act: action execution failed: %s", err)
            else:
                _LOGGER.warning(
                    "ask_and_act: action service '%s' is not in 'domain.service' form",
                    service_str,
                )

        # Build response
        response_text = matched_answer.get("response", "OK")

        # Save conversation turn for multi-turn continuity
        self._save_conversation_turn(
            conversation_id, user_text, response_text, extra_system_prompt
        )

        response = intent.IntentResponse(language=user_input.language)
        response.async_set_speech(_normalize_for_tts(response_text))
        return conversation.ConversationResult(
            response=response,
            conversation_id=conversation_id,
        )

    # =========================================================================
    # Follow-up Conversation (Continuing Conversation)
    # =========================================================================

    @staticmethod
    def _response_has_follow_up(response: str | None) -> bool:
        """Check if the LLM response ends with a follow-up question.

        HA's native continuing conversation (2025.4+) uses the same heuristic:
        if the response ends with '?' the voice pipeline keeps the satellite
        listening without requiring the wake word again.

        We add a length gate so trivial responses don't trigger it.
        """
        if not response:
            return False
        stripped = response.rstrip()
        # Must end with '?' and be longer than a trivial response
        return stripped.endswith("?") and len(stripped) > 10

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: ChatLog | None,
    ) -> conversation.ConversationResult:
        """Handle an incoming chat message.

        Uses streaming for local models (LM Studio/vLLM) for faster first-token response.
        Uses simple non-streaming calls for cloud providers (more reliable).
        Supports continuing conversations with conversation_id tracking.
        """
        user_text = _apply_leading_command_bias(
            _apply_stt_corrections(user_input.text.strip())
        )
        self._current_user_query = user_text
        # Fail-open until the router rules on this utterance, so a path that
        # returns before it never inherits the previous turn's verdict.
        self._music_start_allowed = True
        self._current_user_input = user_input
        # Per-turn list context: nothing carried, nothing added yet.
        self._turn_list = None
        self._followup_list = None

        # Get or create conversation_id for tracking
        conversation_id = user_input.conversation_id or str(uuid.uuid4())

        # Get extra_system_prompt (from ask_question, start_conversation, or stored)
        extra_system_prompt = self._get_extra_system_prompt(user_input, chat_log)

        # Load conversation history if this conversation_id has previous turns.
        # This enables multi-turn flows like:
        #   - start_conversation / ask_and_act follow-ups (has extra_system_prompt)
        #   - Native continuing conversation (shopping list chaining, etc.)
        # The FRESH DATA system prompt rule prevents stale status data from being reused.
        history = self._get_conversation_history(user_input.conversation_id)

        # If conversation_id-based history lookup missed (HA replaces ULIDs
        # between turns), fall back to the entity-level followup cache.
        # This injects ONLY the follow-up question — no data/tool results —
        # so the LLM knows what it asked without reusing stale status data.
        is_followup_response = False
        if self._pending_followup and time.time() - self._pending_followup["timestamp"] < FOLLOWUP_TIMEOUT_SECONDS:
            # A garbled retry must start CLEAN. Injecting the unintelligible
            # utterance plus our own "Sorry, I didn't catch that" primes the
            # model to report garbled again, so the user gets stuck repeating
            # themselves even once STT returns a perfectly good transcript
            # (observed 2026-07-29: three consecutive garble reports on
            # "Play is it my love by oh he did"). Keep is_followup_response
            # True so dismissal detection still ends the loop on "no thanks".
            if not history and not self._pending_followup.get("garbled"):
                history = [
                    {"role": "user", "content": self._pending_followup["user_query"]},
                    {"role": "assistant", "content": self._pending_followup["assistant_question"]},
                ]
            # Mark as follow-up regardless of whether history came from
            # _get_conversation_history or the pending cache.  When HA reuses
            # the conversation_id, history IS found via the dict lookup, but
            # the user is still responding to our follow-up question.  Without
            # this flag the broader dismissal check won't activate.
            is_followup_response = True
            # The list the previous turn added to, for a follow-up add that
            # names none. A garbled retry carries no context (see above).
            if not self._pending_followup.get("garbled"):
                self._followup_list = self._pending_followup.get("list")
            _LOGGER.info(
                "Using cached followup context (question='%s')",
                self._pending_followup["assistant_question"][:60],
            )

        _LOGGER.info(
            "PureLLM processing: '%s' provider=%s conversation_id=%s history_turns=%d extra_prompt=%s followup=%s",
            user_text, self.provider, conversation_id[:8] if conversation_id else "new",
            len(history) // 2, bool(extra_system_prompt), is_followup_response
        )

        if extra_system_prompt:
            _LOGGER.debug("extra_system_prompt received (%d chars)", len(extra_system_prompt))

        # --- ask_and_act: code-based answer matching and direct action execution ---
        ask_act_result = await self._try_ask_and_act_match(
            extra_system_prompt, user_text, user_input, conversation_id
        )
        if ask_act_result is not None:
            return ask_act_result

        # --- Short-circuit dismissals ---
        # When the user says "no", "done", "stop", etc. as a bare utterance,
        # skip the LLM call entirely. Without this, the LLM misinterprets
        # bare words — it either force-calls a tool (repeating old status)
        # or asks a clarifying question that ends with "?" which triggers
        # continue_conversation=True, creating an infinite listen loop.
        #
        # We intentionally do NOT require conversation history here because
        # HA's ChatSession conversation_id tracking may not align with our
        # internal history dict (PureLLM overrides async_process, bypassing
        # the base ConversationEntity's ChatSession context manager).
        # A bare "no" or "stop" is never a meaningful standalone voice query.
        #
        # For follow-up responses (is_followup_response=True), we use a
        # broader fuzzy check via _is_followup_dismissal() to catch STT
        # variations like "no I'm fine", "nah that's ok", etc. that the
        # exact-match set misses. Without this, those phrases reach the LLM
        # which re-calls the thermostat tool and repeats the status.
        _user_clean = _clean_for_match(user_text)
        if _user_clean in _DISMISSALS or (
            is_followup_response and _is_followup_dismissal(_user_clean)
        ):
            _LOGGER.info(
                "Dismissal '%s' detected (followup=%s) — ending without LLM call",
                user_text, is_followup_response,
            )
            # Clear conversation history and followup cache so the session ends cleanly
            if conversation_id in self._conversation_history:
                del self._conversation_history[conversation_id]
            self._pending_followup = None
            response = intent.IntentResponse(language=user_input.language)
            response.async_set_speech("OK.")
            return conversation.ConversationResult(
                response=response,
                conversation_id=conversation_id,
                continue_conversation=False,
            )

        # Resolve which room/area the satellite is in — used for "here"/"this room" context
        self._current_satellite_room = self._resolve_satellite_room(user_input.device_id)

        all_tools = self._build_tools()
        intents = classify_intent(user_text)
        # Follow-up replies drop the keywords the router keys on: "Yes add
        # peas" after "Added corn to the shopping list. Anything else?" is a
        # NO-MATCH, so manage_list vanishes from the offered tools and the
        # model improvises (control_device on the list entity, web_search).
        # Inherit intents from the exchange that prompted the reply so the
        # same tool family stays on the table. Direct-classification stays
        # authoritative when it matched; garbled retries never inherit (the
        # cached exchange is the unintelligible one).
        inherited_intents: set[str] = set()
        if (
            not intents
            and is_followup_response
            and self._pending_followup
            and not self._pending_followup.get("garbled")
        ):
            inherited_intents = classify_intent(
                f"{self._pending_followup.get('user_query', '')} "
                f"{self._pending_followup.get('assistant_question', '')}"
            )
            if inherited_intents:
                _LOGGER.info(
                    "PureLLM intent-router: follow-up NO-MATCH → inheriting "
                    "%s from pending exchange",
                    sorted(inherited_intents),
                )
        # A follow-up reply answers an earlier request ("Play jazz" → "Which
        # room?" → "Kitchen"); the router's play/shuffle rule is judged
        # against that request too, or the reply could no longer start the
        # music the user already asked for. Garbled retries carry nothing.
        followup_request = (
            self._pending_followup.get("user_query")
            if (
                is_followup_response
                and self._pending_followup
                and not self._pending_followup.get("garbled")
            )
            else None
        )
        tools = filter_tools_by_intent(
            all_tools, intents or inherited_intents, user_text,
            context_text=followup_request,
        )
        self._music_start_allowed = music_start_requested(user_text, followup_request)
        # Gates the routine-domain guard in _execute_control_device: on a
        # no-match turn, automations/scripts/scenes/buttons are off-limits.
        # Inherited intents deliberately do NOT open that gate — they come
        # from our own follow-up question, not the user's words.
        self._intent_matched = bool(intents)

        lang_code = (user_input.language or "en").split("-")[0].lower()
        system_prompt = self._get_effective_system_prompt(
            language_code=lang_code,
            room=self._current_satellite_room,
            conversational=not (intents or inherited_intents),
        )

        # A music-intent turn without play/shuffle gets the rule spelled out,
        # so the model knows why its music tool cannot start anything. Per
        # turn, so it stays out of the cached prompt.
        if not self._music_start_allowed and "music" in (intents or inherited_intents):
            system_prompt += MUSIC_START_RULE_NOTE

        # Append extra_system_prompt if provided (from start_conversation).
        # Not part of the cache key since it's per-conversation, not per-turn.
        if extra_system_prompt:
            system_prompt = f"{system_prompt}\n\nAdditional context:\n{extra_system_prompt}"

        try:
            if self.provider == PROVIDER_LM_STUDIO:
                stream = self._stream_openai_compatible(
                    user_text, tools, system_prompt, self.max_tokens, history,
                    force_tool_call=bool(intents or inherited_intents),
                )

                final_response = ""
                if chat_log is not None:
                    # Forward LLM token deltas to HA's chat_log so the assist pipeline
                    # can stream sentence boundaries to wyoming_openai in real time.
                    # wyoming_openai's pySBD-based chunker only triggers parallel
                    # TTS_CONCURRENT_REQUESTS=3 dispatch when it sees SynthesizeChunk
                    # events with sentence breaks — which only arrive if we stream.
                    async def _deltas_for_chat_log():
                        yield {"role": "assistant"}
                        async for d in stream:
                            if "content" in d:
                                yield {"content": d["content"]}

                    async for content in chat_log.async_add_delta_content_stream(
                        self.entity_id, _deltas_for_chat_log()
                    ):
                        # AssistantContent has a .content attribute with the assembled text
                        if getattr(content, "content", None):
                            final_response += content.content
                else:
                    # Fallback: no chat_log (legacy path). Drain stream into final_response only.
                    async for delta in stream:
                        if "content" in delta:
                            final_response += delta["content"]

            elif self.provider == PROVIDER_ANTHROPIC:
                final_response = _sanitize_llm_response(await self._call_anthropic(
                    user_text, tools, system_prompt, self.max_tokens, history,
                ))
            else:
                final_response = "Unknown provider."

            _LOGGER.info("PureLLM response (%d chars): %s", len(final_response) if final_response else 0, (final_response or "")[:100])

        except Exception as err:
            _LOGGER.error("PureLLM error: %s", err, exc_info=True)
            final_response = "Sorry, there was an error."

        # --- Continuing conversation (HA 2025.4+ native support) ---
        # If the response ends with a question, tell the voice pipeline to
        # keep the satellite listening after TTS finishes — no wake word needed.
        # GUARDS:
        # - Never continue if this came from start_conversation/ask_and_act
        #   (has extra_system_prompt) to prevent infinite loops with those flows.
        # NOTE: We intentionally do NOT block keep_listening when
        # is_followup_response is True.  Blocking it caused regressions:
        # (1) stale _pending_followup (voice pipeline timeout without user
        #     response) poisoned fresh AC status queries within the timeout
        #     window, preventing the "Want me to adjust?" follow-up;
        # (2) shopping-list multi-item chaining broke because adding a second
        #     item IS a follow-up response that needs keep_listening=True.
        # Double-confirmation is prevented instead by:
        # - FOLLOWUP_TIMEOUT_SECONDS (30s) expiring stale pending followups
        # - Code-level dismissal detection (_DISMISSALS + _is_followup_dismissal)
        # - System prompt: "NEVER chain follow-ups"
        keep_listening = (
            not extra_system_prompt
            and self._response_has_follow_up(final_response)
        )
        if keep_listening:
            _LOGGER.info("Continuing conversation: response ends with follow-up question")

            # Cache followup context on the entity itself.
            # HA's ChatSession replaces conversation_ids between turns, so the
            # dict-based _conversation_history lookup will miss on the next turn.
            # Keep the FULL assistant response (e.g. "Added milk. Anything else?")
            # so the LLM sees the confirmation pattern and knows the item was
            # already added — prevents missing confirmations and duplicate adds.
            self._pending_followup = {
                "user_query": user_text,
                "assistant_question": final_response or "",
                "timestamp": time.time(),
                # A "say that again" turn carries no reusable context — see the
                # skip in the followup-injection block below.
                "garbled": final_response == _GARBLED_SPEECH_REPLY,
                # The list this turn added to (None when it added nothing), so
                # "Also peanut butter." lands on the same list.
                "list": self._turn_list,
            }
            _LOGGER.debug(
                "Cached followup context: user='%s' question='%s'",
                user_text, final_response,
            )
        else:
            # Not a continuing conversation — clear any stale followup cache
            self._pending_followup = None
            # ...and the history saved for that follow-up. It exists so the
            # NEXT turn can answer our question; this turn was that next turn
            # (or an unrelated one), so it has served its purpose. Left in
            # place it was replayed into every later one-shot turn on the same
            # conversation_id: one-shot turns never overwrite it, and each
            # read refreshes its 5-minute expiry, so it never aged out.
            # 2026-12-06: "It's Layla's bedtime." → "...help with the
            # routine?" stayed attached for 9 minutes, and "Play Pretty Little
            # Baby" from the master bedroom went to the nursery 3/5 times
            # (replayed against the brain: 5/10 with that exchange attached,
            # 0/8 without). start_conversation / ask_and_act flows carry
            # extra_system_prompt and keep their history.
            if not extra_system_prompt and self._conversation_history.pop(
                conversation_id, None
            ):
                _LOGGER.info(
                    "Follow-up history for conversation %s cleared (turn did "
                    "not continue the conversation)",
                    conversation_id[:8] if conversation_id else "new",
                )

        # Save conversation history ONLY when:
        # - Continuing conversation (keep_listening) — shopping list loop needs context
        # - start_conversation/ask_and_act flow (extra_system_prompt)
        # Do NOT save for regular one-shot turns — stale history causes the LLM
        # to copy previous answers instead of calling tools for fresh data.
        if keep_listening or extra_system_prompt:
            self._save_conversation_turn(
                conversation_id, user_text, final_response or "", extra_system_prompt,
                keep_only_last=keep_listening,
            )

        response = intent.IntentResponse(language=user_input.language)
        speech_text = _normalize_for_tts(final_response) if final_response else "No response."
        response.async_set_speech(speech_text)

        return conversation.ConversationResult(
            response=response,
            conversation_id=conversation_id,
            continue_conversation=keep_listening,
        )

    async def _call_anthropic(
        self,
        user_text: str,
        tools: list,
        system_prompt: str,
        max_tokens: int,
        history: list[dict] | None = None,
    ) -> str:
        """Non-streaming Anthropic Claude Messages API call with tool use and history."""
        # Convert OpenAI-style tool defs to Anthropic format.
        anthropic_tools = []
        for tool in tools:
            func = tool.get("function", {})
            anthropic_tools.append({
                "name": func.get("name"),
                "description": func.get("description"),
                "input_schema": func.get("parameters", {"type": "object", "properties": {}}),
            })

        messages: list[dict] = []
        if history:
            for msg in history:
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_text})

        called_tools: set[str] = set()
        url = f"{self.base_url}/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
            "content-type": "application/json",
        }

        for iteration in range(5):
            payload: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": messages,
                "temperature": self.temperature,
            }
            if anthropic_tools:
                payload["tools"] = anthropic_tools
                # Force tool calling on first iteration to prevent hallucination.
                # (Dismissals never reach this path — they return early in
                # _async_handle_message before any LLM call.)
                if iteration == 0:
                    payload["tool_choice"] = {"type": "any"}
                else:
                    payload["tool_choice"] = {"type": "auto"}

            _LOGGER.debug("Anthropic API call to %s (model=%s)", url, self.model)

            async with self._session.post(url, json=payload, headers=headers, timeout=120) as resp:
                if resp.status != 200:
                    error = await resp.text()
                    _LOGGER.error("Anthropic API error %d: %s", resp.status, error)
                    return "Error calling Anthropic API."

                data = await resp.json()

            content_blocks = data.get("content", [])
            stop_reason = data.get("stop_reason")
            text_response = ""
            tool_uses: list[dict] = []

            for block in content_blocks:
                btype = block.get("type")
                if btype == "text":
                    text_response += block.get("text", "")
                elif btype == "tool_use":
                    tool_uses.append(block)

            if tool_uses:
                # Anthropic requires every tool_use in an assistant turn to
                # have a matching tool_result in the next user turn, so we
                # can't drop tool_use blocks. But empty text blocks (which
                # Claude sometimes emits alongside tool_use) are rejected
                # on replay, so filter those out and strip any cache_control.
                sanitized: list[dict] = []
                for block in content_blocks:
                    if block.get("type") == "text" and not (block.get("text") or "").strip():
                        continue
                    sanitized.append({k: v for k, v in block.items() if k != "cache_control"})
                messages.append({"role": "assistant", "content": sanitized})

                tool_results = []
                for tu in tool_uses:
                    # Normalize args for dedup: strip empty/None values so
                    # {"item":"x","list_name":""} and {"item":"x"} match.
                    _input = tu.get("input", {}) or {}
                    _dedup = {k: v for k, v in _input.items() if v is not None and v != ""}
                    tool_key = f"{tu['name']}:{json.dumps(_dedup, sort_keys=True)}"

                    if tool_key in called_tools:
                        _LOGGER.debug("Anthropic: deduped repeated tool call: %s", tu["name"])
                        resp_content = "Already executed."
                    else:
                        called_tools.add(tool_key)
                        result = await self._execute_tool(tu["name"], _input)
                        # Serialize the full dict so extra fields like
                        # "instruction" reach the LLM (e.g. thermostat check
                        # includes an instruction to ask a follow-up).
                        if isinstance(result, dict):
                            resp_content = json.dumps(result, ensure_ascii=False)
                        else:
                            resp_content = str(result)

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": resp_content,
                    })

                messages.append({"role": "user", "content": tool_results})
                continue

            if text_response:
                return text_response

            if stop_reason == "end_turn":
                break

        return "Could not get response."

    # =========================================================================
    # Streaming LLM Provider Methods
    # =========================================================================

    async def _stream_openai_compatible(
        self,
        user_text: str,
        tools: list[dict],
        system_prompt: str,
        max_tokens: int,
        history: list[dict] | None = None,
        force_tool_call: bool = True,
    ) -> AsyncGenerator[ContentDelta, None]:
        """Stream from OpenAI-compatible API with tool support and conversation history.

        force_tool_call=False skips the hard-grounding forced first-turn call
        for utterances the intent router could not classify (see below).
        """
        messages = [
            {"role": "system", "content": system_prompt},
        ]

        # 2026-09-06 v8.6.24: on ACTION turns (force_tool_call=True) fold the
        # prior exchange into the user message instead of replaying it as
        # role messages. Replayed as messages, "Added tomatoes to the shopping
        # list. Anything else?" is a text-only assistant turn the model
        # imitates: under tool_choice="required" Ornith-1.5 first writes the
        # spoken confirmation, then never reaches the tool call and repeats
        # the sentence until max_tokens (sanitizer: "50 repeated sentences",
        # no `Tool call:` line, item never added). Measured against the live
        # brain: history-as-messages -> 64 tokens of preamble before the call
        # on a short prompt and a 500-token loop on the real one; folded ->
        # immediate clean manage_list call 6/6, list_name carried over.
        # Conversational turns keep normal message history.
        folded_user = fold_history_into_user(history, user_text) if force_tool_call else None
        if folded_user is not None:
            messages.append({"role": "user", "content": folded_user})
        else:
            if history:
                messages.extend(history)
            messages.append({"role": "user", "content": user_text})

        called_tools: set[str] = set()
        last_tool_speech: str | None = None
        last_search_label = ""
        # Music-search give-up tracking. A miss used to send the model hunting
        # through spelling variants until the iteration cap, ending the turn on
        # "Sorry, the LLM failed to respond" instead of "I couldn't find it".
        failed_searches = 0
        last_failed_search: str | None = None

        for iteration in range(5):  # Max 5 tool iterations
            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": max_tokens,
                "top_p": self.top_p,
                "stream": True,
            }
            if tools:
                kwargs["tools"] = tools
                # Streaming calls use "auto". OpenAI-compatible servers
                # (notably vLLM) leak tool calls into message content as raw
                # JSON when tool_choice="required" is combined with streaming,
                # which PureLLM would then speak verbatim. The first turn is
                # instead forced via a NON-streaming required call below.
                kwargs["tool_choice"] = "auto"

            accumulated_content = ""
            tool_calls_buffer: list[dict] = []

            try:
                # HARD GROUNDING: on the first turn of a normal request, force
                # a tool call with a non-streaming tool_choice="required"
                # request. Non-streaming sidesteps the required+streaming leak
                # bug, and costs no perceived latency — a tool-call turn is
                # never spoken until the final synthesis turn anyway.
                # (Dismissals never reach this path — they return early in
                # _async_handle_message before any LLM call.)
                # 2026-07-27 v7.64.0: only force when the intent router matched
                # something. On NO-MATCH the caller passes force_tool_call=False:
                # a conversational utterance ("say X", "what can I ask you?") has
                # no tool to ground against, so tool_choice="required" made the
                # model pick the most harmless-looking tool in the core bundle —
                # usually get_current_datetime — and the user got the time instead
                # of an answer. Matched intents keep hard grounding unchanged.
                forced = False
                if (
                    iteration == 0
                    and tools
                    and force_tool_call
                    and self._required_tool_choice_supported
                ):
                    try:
                        resp = await self.client.chat.completions.create(
                            **{**kwargs, "stream": False, "tool_choice": "required"}
                        )
                        msg = resp.choices[0].message if resp.choices else None
                        if msg is not None:
                            accumulated_content = msg.content or ""
                            for tc in (msg.tool_calls or []):
                                fn = getattr(tc, "function", None)
                                tool_calls_buffer.append({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": (fn.name or "") if fn else "",
                                        "arguments": (fn.arguments or "") if fn else "",
                                    },
                                })
                            forced = True
                    except Exception as err:
                        status = getattr(err, "status_code", None)
                        if status is not None and 400 <= status < 500:
                            # Server rejects tool_choice="required" — stop
                            # trying it and use streaming auto from now on.
                            self._required_tool_choice_supported = False
                            _LOGGER.warning(
                                "Server rejected tool_choice='required' (HTTP %s); "
                                "disabling forced tool choice", status
                            )
                        else:
                            _LOGGER.warning(
                                "Forced tool-choice call failed (%s); falling back "
                                "to streaming for this turn", err
                            )

                # When the first turn was handled by the forced non-streaming
                # call, skip streaming entirely (empty stream) — the result is
                # already in accumulated_content / tool_calls_buffer.
                stream = None if forced else await self.client.chat.completions.create(**kwargs)

                # Sentence streaming (v8.8.0): only the synthesis turn AFTER a
                # tool ran, and never when the fabricated-playback guard below
                # could fire (search_music ran, control_music did not) — that
                # guard needs the whole reply before anything is spoken.
                streamer = None
                if (
                    _STREAM_SENTENCES
                    and stream is not None
                    and called_tools
                    and not (
                        _tool_ran(called_tools, "search_music")
                        and not _tool_ran(called_tools, "control_music")
                    )
                ):
                    streamer = SpokenSentenceStreamer(
                        max_chars=_RESPONSE_MAX_CHARS,
                        garbled_reply=_GARBLED_SPEECH_REPLY,
                        emoji_re=_RE_EMOJI,
                    )

                try:
                    async for chunk in (stream if stream is not None else _empty_stream()):
                        if not chunk.choices:
                            continue

                        delta = chunk.choices[0].delta

                        # Accumulate content (yield later only if no tool calls)
                        if delta.content:
                            accumulated_content += delta.content
                            if streamer is not None and not tool_calls_buffer:
                                for sentence in streamer.feed(delta.content):
                                    yield {"content": sentence}

                        # Accumulate tool calls (new format)
                        if delta.tool_calls:
                            for tc_delta in delta.tool_calls:
                                # Default index to 0 if missing (common with local LLMs)
                                idx = tc_delta.index if tc_delta.index is not None else 0
                                while len(tool_calls_buffer) <= idx:
                                    tool_calls_buffer.append({
                                        "id": None,
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""}
                                    })

                                current = tool_calls_buffer[idx]
                                if tc_delta.id:
                                    current["id"] = tc_delta.id
                                if tc_delta.function:
                                    if tc_delta.function.name:
                                        current["function"]["name"] += tc_delta.function.name
                                    if tc_delta.function.arguments:
                                        current["function"]["arguments"] += tc_delta.function.arguments

                        # Handle legacy function_call format (some local LLMs use this)
                        if hasattr(delta, "function_call") and delta.function_call and not delta.tool_calls:
                            if not tool_calls_buffer:
                                tool_calls_buffer.append({
                                    "id": "call_legacy_0",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""}
                                })
                            current = tool_calls_buffer[0]
                            if delta.function_call.name:
                                current["function"]["name"] += delta.function_call.name
                            if delta.function_call.arguments:
                                current["function"]["arguments"] += delta.function_call.arguments
                finally:
                    if stream is not None:
                        await stream.close()

                # Rescue tool calls that leaked into content as raw markup
                # (Qwen-Coder XML dialect / literal <tool_call> JSON) instead
                # of arriving as structured tool_calls deltas.
                if (
                    not tool_calls_buffer
                    and accumulated_content
                    and ("<function=" in accumulated_content
                         or "<tool_call>" in accumulated_content)
                ):
                    rescued = _parse_leaked_xml_tool_calls(accumulated_content)
                    if rescued:
                        _LOGGER.warning(
                            "Rescued %d tool call(s) leaked into content as raw markup: %s",
                            len(rescued),
                            [tc["function"]["name"] for tc in rescued],
                        )
                        tool_calls_buffer = rescued
                        accumulated_content = ""

                # Debug: log what the LLM produced
                if not accumulated_content and not tool_calls_buffer:
                    _LOGGER.debug("LLM produced no content and no tool calls on iteration %d", iteration)
                elif tool_calls_buffer:
                    _LOGGER.debug("LLM produced %d tool call(s): %s",
                                len(tool_calls_buffer),
                                [tc.get("function", {}).get("name", "?") for tc in tool_calls_buffer])

                # Process tool calls if any
                # Generate synthetic IDs for tool calls missing them (common with local LLMs)
                for i, tc in enumerate(tool_calls_buffer):
                    if not tc.get("id") and tc.get("function", {}).get("name"):
                        tc["id"] = f"call_{iteration}_{i}"

                valid_tool_calls = [
                    tc for tc in tool_calls_buffer
                    if tc.get("id") and tc.get("function", {}).get("name")
                ]

                unique_tool_calls = []
                for tc in valid_tool_calls:
                    # Normalize JSON for dedup: parse, strip empty/None values,
                    # and sort keys so {"item":"x","list_name":""} matches {"item":"x"}.
                    try:
                        _parsed = json.loads(tc["function"]["arguments"])
                        _dedup = {k: v for k, v in _parsed.items() if v is not None and v != ""}
                        _norm_args = json.dumps(_dedup, sort_keys=True)
                    except (json.JSONDecodeError, TypeError):
                        _norm_args = tc["function"]["arguments"]
                    tool_key = f"{tc['function']['name']}:{_norm_args}"
                    if tool_key not in called_tools:
                        called_tools.add(tool_key)
                        unique_tool_calls.append(tc)
                    else:
                        _LOGGER.debug("LLM repeated tool call (deduped): %s", tc['function']['name'])

                # Garbled-speech short-circuit: the no-op tool's canned reply
                # is FINAL — speak it directly with no synthesis turn (a
                # synthesis turn after this tool is where v7.50.0's spoken
                # junk came from). Nothing to execute; the tool has no effect.
                if any(
                    tc["function"]["name"] == "report_garbled_speech"
                    for tc in unique_tool_calls
                ):
                    _LOGGER.info("Garbled speech reported by LLM; speaking canned reply")
                    yield {"content": _GARBLED_SPEECH_REPLY}
                    return

                if unique_tool_calls:
                    if streamer is not None and streamer.emitted_any:
                        _LOGGER.warning(
                            "Sentence streaming already spoke %d chars before the model "
                            "called a tool on iteration %d", streamer.emitted_chars, iteration,
                        )
                    _LOGGER.info("Executing %d tool call(s)", len(unique_tool_calls))

                    # Add assistant message with tool calls to conversation
                    messages.append({
                        "role": "assistant",
                        "content": accumulated_content if accumulated_content else "",
                        "tool_calls": unique_tool_calls
                    })

                    # Execute tools in parallel
                    tool_tasks = []
                    for tool_call in unique_tool_calls:
                        # Some backends emit the name with stray whitespace
                        # (" get_sports_info") — the model chose a real tool,
                        # so match it by its trimmed name.
                        tool_call["function"]["name"] = tool_call["function"]["name"].strip()
                        tool_name = tool_call["function"]["name"]
                        try:
                            arguments = json.loads(tool_call["function"]["arguments"])
                        except json.JSONDecodeError:
                            arguments = {}

                        _LOGGER.info("Tool call: %s(%s)", tool_name, arguments)

                        if tool_name == "search_music":
                            _q = (arguments.get("query") or "").strip()
                            _a = (arguments.get("artist") or "").strip()
                            last_search_label = (
                                f"{_q} by {_a}" if _q and _a else (_q or _a)
                            )

                        # Deterministic loop stop: after two searches came back
                        # empty, further catalog searches this turn cannot
                        # succeed — the model is just permuting the query. Skip
                        # the MA/MusicBrainz round-trip and hand back the
                        # terminal instruction instead of burning an iteration.
                        if tool_name == "search_music" and failed_searches >= 2:
                            _LOGGER.info(
                                "Search budget exhausted (%d empty searches); "
                                "short-circuiting %s", failed_searches, tool_name,
                            )
                            tool_tasks.append(_already_resolved({
                                "results": [],
                                "message": f"Already searched — {last_failed_search} "
                                           f"is not in the catalog.",
                                "instruction": (
                                    "STOP SEARCHING. The catalog has been checked "
                                    "and this is not available. Tell the user you "
                                    "couldn't find it. Do not call any more tools."
                                ),
                            }))
                            continue

                        tool_tasks.append(self._execute_tool(tool_name, arguments))

                    tool_results = await asyncio.gather(*tool_tasks, return_exceptions=True)

                    for tool_call, result in zip(unique_tool_calls, tool_results, strict=True):
                        if isinstance(result, Exception):
                            _LOGGER.error("Tool %s failed: %s", tool_call["function"]["name"], result)
                            result = {"error": str(result)}

                        # Get content for the message.
                        # Serialize the full dict so extra fields like
                        # "instruction" reach the LLM (e.g. thermostat
                        # check includes an instruction to ask a follow-up).
                        if isinstance(result, dict):
                            content = json.dumps(result, ensure_ascii=False)
                            # Remember a tool-provided spoken response so we can fall
                            # back to it if the LLM returns an empty synthesis turn
                            # (some local model templates do this after tool calls).
                            if result.get("response_text"):
                                last_tool_speech = result["response_text"]
                            # Track empty catalog searches so the turn can end
                            # honestly ("I couldn't find X") instead of with the
                            # generic LLM-failure message.
                            if tool_call["function"]["name"] in ("search_music", "control_music"):
                                if "results" in result and not result["results"]:
                                    failed_searches += 1
                                    last_failed_search = _describe_search(
                                        tool_call, last_failed_search,
                                    )
                                elif result.get("instruction") and result.get("error"):
                                    failed_searches += 1
                                    last_failed_search = _describe_search(
                                        tool_call, last_failed_search,
                                    )
                        else:
                            content = str(result)

                        _LOGGER.debug("Tool result for %s: %s", tool_call["function"]["name"], content[:200])

                        # Add tool result to messages for next iteration
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": content,
                        })

                    # Continue to next iteration to get LLM's response after tools
                    continue

                # Sentence-streamed reply: everything spoken so far went out as
                # it completed; release the unterminated tail and finish. If a
                # "<" put the streamer on hold, the held text gets the normal
                # whole-text sanitizer. If nothing was released at all, fall
                # through to the unchanged whole-reply path below.
                if streamer is not None and streamer.emitted_any:
                    for sentence in streamer.finish():
                        yield {"content": sentence}
                    if streamer.held and streamer.buffer.strip():
                        tail = _sanitize_llm_response(streamer.buffer)
                        if tail:
                            yield {"content": tail}
                    return

                # No tool calls - yield content and we're done
                if accumulated_content:
                    # search_music is READ-ONLY: it returns candidates and the
                    # model is meant to follow up with control_music. When the
                    # catalog has no real match it gets a list of near-misses,
                    # picks one, and SAYS it is playing without ever calling
                    # control_music — nothing plays and only the silence tells
                    # you ("play wele wele by angelique kidjo" answered
                    # 'Playing "We We"', 2026-09-01). If a catalog search ran
                    # this turn and no play did, a playback claim is FALSE, so
                    # say what actually happened instead of speaking it.
                    if (
                        _tool_ran(called_tools, "search_music")
                        and not _tool_ran(called_tools, "control_music")
                        and _claims_playback(accumulated_content)
                    ):
                        _LOGGER.warning(
                            "Fabricated playback claim after search_music with no "
                            "control_music — replacing: %s", accumulated_content[:120],
                        )
                        label = f" {last_search_label}" if last_search_label else " that"
                        yield {"content": f"I couldn't find{label} in the music catalog."}
                        return

                    # A turn where NO tool ran has nothing factual to report —
                    # clamp to the conversational cap (see _CONVERSATIONAL_MAX_*).
                    yield {"content": _sanitize_llm_response(
                        accumulated_content, conversational=not called_tools,
                    )}
                    return

                _LOGGER.debug("LLM iteration %d: no content and no tool calls, breaking", iteration)
                break

            except Exception as e:
                _LOGGER.error("OpenAI API error: %s", e, exc_info=True)
                yield {"content": "Sorry, there was an error processing your request."}
                return

        # If we get here, the LLM failed to produce a response after all iterations.
        # Fall back to the last tool's response_text if it provided one — the action
        # already ran, so speak its confirmation instead of an error. (Covers local
        # models that emit an empty synthesis turn after a successful tool call.)
        if last_tool_speech:
            _LOGGER.info("LLM gave no final text; speaking tool response_text fallback")
            yield {"content": last_tool_speech}
            return
        # Every search this turn came back empty: we KNOW the outcome, so say it
        # plainly rather than blaming the model. "Sorry, the LLM failed to
        # respond" for a song that simply isn't in the catalog reads as a broken
        # assistant (2026-07-26).
        if last_failed_search:
            _LOGGER.info(
                "LLM hit the iteration cap after %d empty searches; speaking an "
                "honest not-found reply for %s", failed_searches, last_failed_search,
            )
            yield {"content": f"I couldn't find {last_failed_search} in the music catalog."}
            return
        _LOGGER.error("LLM produced no response after %d iterations", iteration + 1)
        yield {"content": "Sorry, the LLM failed to respond. Please try again."}

    # =========================================================================
    # Notification Helpers
    # =========================================================================

    async def _send_notification(
        self,
        notification_data: dict[str, Any],
        notification_type: str = "notification",
    ) -> None:
        """Send notification to all configured notification entities."""
        _LOGGER.info("%s notification data: %s", notification_type.capitalize(), notification_data)

        for entity_id in self.notification_entities:
            service_name = entity_id.replace("notify.", "") if entity_id.startswith("notify.") else entity_id
            _LOGGER.info("Calling notify.%s for %s", service_name, notification_type)
            try:
                await self.hass.services.async_call(
                    "notify",
                    service_name,
                    notification_data,
                    blocking=False,
                )
                _LOGGER.info("Successfully sent %s notification to %s", notification_type, service_name)
            except Exception as notify_err:
                _LOGGER.error("Failed to send %s notification to %s: %s", notification_type, entity_id, notify_err)

    def _build_notification_data(
        self,
        title: str,
        message: str,
        actions: list[dict] | None = None,
        click_url: str = "",
        image_url: str = "",
    ) -> dict[str, Any]:
        """Build standard notification data structure."""
        data: dict[str, Any] = {
            "push": {"interruption-level": "time-sensitive"},
        }

        if click_url:
            data["url"] = click_url
            data["clickAction"] = click_url

        if actions:
            data["actions"] = actions

        if image_url:
            data["image"] = image_url
            data["attachment"] = {"url": image_url, "content-type": "jpeg"}

        return {"title": title, "message": message, "data": data}

    async def _send_places_notification(self, places_result: dict[str, Any]) -> None:
        """Send notification with places/directions info to configured devices."""
        try:
            places = places_result.get("places", [])
            query = places_result.get("query", "location")

            _LOGGER.info("Sending places notification for query: %s, places count: %d", query, len(places))

            if not places:
                return

            top_place = places[0]
            place_name = top_place.get("name", "Unknown")
            address = top_place.get("short_address") or top_place.get("address", "")
            distance = top_place.get("distance_miles")
            directions_url = top_place.get("directions_url", "")
            website = top_place.get("website", "")
            phone = top_place.get("phone", "")
            coordinates = top_place.get("coordinates", {})

            apple_maps_url = ""
            if coordinates and coordinates.get("lat") and coordinates.get("lng"):
                lat, lng = coordinates["lat"], coordinates["lng"]
                apple_maps_url = f"https://maps.apple.com/?daddr={lat},{lng}&dirflg=d"

            title = f"📍 {place_name}"
            message_parts = []
            if address:
                message_parts.append(address)
            if distance:
                message_parts.append(f"{distance:.1f} miles away")
            message = "\n".join(message_parts) if message_parts else place_name

            actions = []
            if directions_url:
                actions.append({"action": "URI", "title": "🗺️ Google Maps", "uri": directions_url})
            if apple_maps_url:
                actions.append({"action": "URI", "title": "🍎 Apple Maps", "uri": apple_maps_url})
            if website:
                actions.append({"action": "URI", "title": "🌐 Website", "uri": website})
            if phone:
                phone_clean = "".join(c for c in phone if c.isdigit() or c == "+")
                actions.append({"action": "URI", "title": "📞 Call", "uri": f"tel:{phone_clean}"})

            notification_data = self._build_notification_data(
                title, message, actions, directions_url or apple_maps_url
            )
            await self._send_notification(notification_data, "places")

        except Exception as err:
            _LOGGER.error("Error sending places notification: %s", err, exc_info=True)

    async def _send_camera_notification(self, camera_result: dict[str, Any]) -> None:
        """Send camera snapshot notification using the SgtBatten blueprint approach.

        Constructs absolute URLs and iOS-specific attachment fields so the
        notification image works reliably through Nabu Casa and on iOS devices.
        """
        try:
            location = camera_result.get("location", "Camera")
            description = camera_result.get("description", "")
            snapshot_url = camera_result.get("snapshot_url") or ""
            camera_name = camera_result.get("camera_name", "")

            _LOGGER.info(
                "Sending camera notification for: %s (camera_name=%s)",
                location, camera_name,
            )

            # --- Absolute URL (SgtBatten approach) ---
            # iOS companion app needs a full URL, not a relative path.
            # get_url returns the external URL (e.g. Nabu Casa) when available.
            base_url = ""
            try:
                from homeassistant.helpers.network import get_url
                base_url = get_url(self.hass, prefer_external=True).rstrip("/")
            except Exception:
                _LOGGER.debug("Could not determine HA base URL for camera notification")

            image_url = (
                f"{base_url}{snapshot_url}"
                if base_url and snapshot_url
                else snapshot_url
            )

            title = f"📷 {location}"
            message = description if description else "Camera check completed."

            # --- Notification payload ---
            data: dict[str, Any] = {
                "push": {"interruption-level": "time-sensitive"},
            }

            # Tap action -> open the camera's fullscreen live view on the
            # "camera-live" dashboard.  A dashboard path (not entityId:) because
            # the more-info camera dialog requires a manual play tap (unmuted
            # autoplay is blocked) and leaks audio after close; the dashboard's
            # picture-entity live card autoplays muted and tears down cleanly.
            live_view_path = f"/camera-live/{camera_name}" if camera_name else ""
            if live_view_path:
                data["url"] = live_view_path
                data["clickAction"] = live_view_path

            # Image attachment - iOS needs explicit content-type, and its
            # companion app percent-encodes "?" in attachment URLs (requests a
            # literal filename -> 404), so the iOS attachment must carry no
            # query params. Android's image field tolerates the ?t= cache-buster.
            if image_url:
                data["image"] = image_url
                data["attachment"] = {
                    "url": image_url.split("?")[0],
                    "content-type": "jpeg",
                }

            # Action buttons
            actions = []
            if live_view_path:
                actions.append({
                    "action": "URI",
                    "title": "🎥 Watch Live Feed",
                    "uri": live_view_path,
                    "icon": "sfsymbols:video.fill",
                })
            if actions:
                data["actions"] = actions

            notification_data = {"title": title, "message": message, "data": data}
            await self._send_notification(notification_data, "camera")

        except Exception as err:
            _LOGGER.error("Error sending camera notification: %s", err, exc_info=True)

    async def _send_search_notification(self, search_result: dict[str, Any]) -> None:
        """Send notification with search result link to configured devices.

        Uses the source_url that best matches the AI-generated answer,
        not just the first search result.
        """
        try:
            query = search_result.get("query", "search")
            source = search_result.get("source", "Web")
            source_url = search_result.get("source_url", "")
            answer = search_result.get("answer", "")

            if not source_url:
                _LOGGER.debug("No source_url in search result, skipping notification")
                return

            _LOGGER.info("Sending search notification: source=%s, url=%s", source, source_url)

            title = f"🔍 {source}"
            message = answer[:150] + "..." if len(answer) > 150 else answer if answer else f"Search: {query}"

            actions = [
                {"action": "URI", "title": f"📖 Read on {source}", "uri": source_url}
            ]

            notification_data = self._build_notification_data(
                title, message, actions, source_url
            )
            await self._send_notification(notification_data, "search")

        except Exception as err:
            _LOGGER.error("Error sending search notification: %s", err, exc_info=True)

    # =========================================================================
    # Tool Execution
    # =========================================================================

    # ------------------------------------------------------------------
    # Room-context-aware tool helpers
    # ------------------------------------------------------------------
    _HERE_PHRASES = frozenset({
        "here", "this room", "in here", "in this room", "current room",
    })

    async def _execute_control_device(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute control_device with satellite room context.

        If the LLM passes an area value that means "here" (e.g. "here",
        "this room") and we know which room the satellite is in, replace
        it with the actual area name so HA's area registry can resolve it.
        """
        area = (arguments.get("area") or "").strip().lower()
        if area in self._HERE_PHRASES and self._current_satellite_room:
            _LOGGER.info(
                "Room context: replacing area='%s' with satellite room '%s'",
                area, self._current_satellite_room,
            )
            arguments["area"] = self._current_satellite_room

        return await device_tool.control_device(
            arguments, self.hass, self.voice_scripts,
            device_id=self._current_user_input.device_id if self._current_user_input else None,
            room_player_mapping=self.room_player_mapping,
            allow_routine_domains=self._intent_matched,
        )

    async def _execute_manage_list(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute manage_list with the list carried over from the previous turn.

        In a chain ("Add bananas to the costco list." -> "Anything else?" ->
        "Also peanut butter.") the model sometimes sends the follow-up add with
        no list_name; manage_list then defaults to the Shopping list while the
        reply still names the other one. The previous turn's list is known, so
        an add that names no list gets it filled in here (same idea as the
        music room context below). An utterance that mentions a list is left
        alone.
        """
        carried = carry_list_name(arguments, self._followup_list, self._current_user_query)
        if carried:
            _LOGGER.info(
                "List context: follow-up add names no list, using '%s' from the previous turn",
                carried,
            )
            arguments["list_name"] = carried

        result = await lists_tool.manage_list(arguments, self.hass)

        if (
            isinstance(result, dict)
            and result.get("success")
            and str(arguments.get("action") or "").strip().lower() == "add"
            and result.get("list")
        ):
            self._turn_list = result["list"]
        return result

    async def _execute_control_music(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute control_music with satellite room context.

        For play/shuffle actions that require a room, if the LLM passes a
        "here"-style room value or omits the room entirely, fill in the
        satellite's room so playback starts on the correct speaker.
        """
        if not self._music_controller:
            return {"error": "Music control not configured"}

        room = (arguments.get("room") or "").strip().lower()
        action = (arguments.get("action") or "").strip().lower()
        needs_room = action in ("play", "shuffle")

        if needs_room and self._current_satellite_room:
            if room in self._HERE_PHRASES or not room:
                _LOGGER.info(
                    "Room context: setting music room='%s' (was '%s') for action='%s'",
                    self._current_satellite_room, room or "<empty>", action,
                )
                arguments["room"] = self._current_satellite_room

        arguments["_user_text"] = self._current_user_query

        # Play-style actions: resolve the track synchronously (so the LLM gets
        # a confirmed response_text to speak) but defer the actual play_media
        # call until after the TTS announcement finishes. For non-play actions
        # like pause/volume/skip, control_music_deferred returns play_action=None
        # and we behave exactly like before.
        result, play_action = await self._music_controller.control_music_deferred(arguments)
        if play_action is not None:
            speech_text = result.get("response_text", "") or ""
            self.hass.async_create_task(
                _play_after_tts_finishes(self.hass, speech_text, play_action),
                name="purellm_play_music_after_tts",
            )
        return result

    async def _execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a tool call."""
        try:
            # Get location and timezone context
            latitude = self.custom_latitude or self.hass.config.latitude
            longitude = self.custom_longitude or self.hass.config.longitude
            hass_tz = dt_util.get_time_zone(self.hass.config.time_zone)

            # No-op garble tool — normally short-circuited before execution;
            # this handler is a safety net if it ever reaches here (e.g.
            # called alongside another tool on a later iteration).
            if tool_name == "report_garbled_speech":
                return {"response_text": _GARBLED_SPEECH_REPLY}

            # Built-in datetime tool
            if tool_name == "get_current_datetime":
                tz, tz_label = hass_tz, self.hass.config.time_zone
                req_tz = (arguments or {}).get("timezone")
                if req_tz:
                    from zoneinfo import ZoneInfo, available_timezones
                    resolved = None
                    try:
                        resolved, tz_label = ZoneInfo(req_tz), req_tz
                    except Exception:
                        # tolerate a bare city/region name (e.g. "London" -> "Europe/London")
                        key = req_tz.strip().replace(" ", "_").lower()
                        for z in available_timezones():
                            if z.lower() == key or z.lower().rsplit("/", 1)[-1] == key:
                                resolved, tz_label = ZoneInfo(z), z
                                break
                    if resolved is None:
                        return {"error": f"Unknown timezone '{req_tz}'. "
                                "Provide an IANA name like 'Europe/London'."}
                    tz = resolved
                now = datetime.now(tz)
                # v8.6.21: no zero-padding ("04:30 PM", "September 03") — the model
                # copied those literally into Spanish replies and the TTS read the
                # zeros aloud. Give it clean parts plus a day-period so it can say
                # "4:30 de la tarde" instead of "04:30 PM".
                hour12 = now.strftime("%I").lstrip("0") or "12"
                day_period = (
                    "morning" if now.hour < 12 else
                    "afternoon" if now.hour < 18 else
                    "evening" if now.hour < 21 else "night"
                )
                return {
                    "date": f"{now:%A}, {now:%B} {now.day}, {now.year}",
                    "time": f"{hour12}:{now:%M} {now:%p}",
                    "time_24h": now.strftime("%H:%M"),
                    "day_period": day_period,
                    "timezone": tz_label,
                    "speak_hint": (
                        "Say the time naturally in the user's language. In Spanish use "
                        "'de la mañana/tarde/noche' instead of AM/PM and never read leading zeros."
                    ),
                }

            # Sports tools (all use same pattern)
            if tool_name in ("get_sports_info", "get_ufc_info", "check_league_games", "list_league_games"):
                handler = getattr(sports_tool, tool_name)
                return await handler(arguments, self._session, hass_tz, self.tavily_api_key)

            # Wikipedia tools
            if tool_name in ("calculate_age", "get_wikipedia_summary"):
                handler = getattr(wikipedia_tool, tool_name)
                return await handler(arguments, self._session)

            # Tool handlers - maps tool name to async callable
            tool_handlers = {
                # Weather & Info
                "get_weather_forecast": lambda: weather_tool.get_weather_forecast(
                    arguments, self._session, self.openweathermap_api_key,
                    latitude, longitude, self._current_user_query
                ),
                "get_calendar_events": lambda: calendar_tool.get_calendar_events(
                    arguments, self.hass, self.calendar_entities, hass_tz
                ),
                # Device control
                "control_thermostat": lambda: thermostat_tool.control_thermostat(
                    arguments, self.hass, self.thermostat_entity,
                    self.thermostat_temp_step, self.thermostat_min_temp,
                    self.thermostat_max_temp, self.format_temp
                ),
                "check_device_status": lambda: device_tool.check_device_status(
                    arguments, self.hass,
                    self._current_user_query, self.format_temp
                ),
                "check_plant_status": lambda: plants_tool.check_plant_status(
                    arguments, self.hass, self._current_user_query
                ),
                "control_device": lambda: self._execute_control_device(arguments),
                # TV transport = control_device with the domain pinned to
                # media_player, so "the Shield" can never land on a switch or
                # an MA speaker. See tools/definitions.py control_tv.
                "control_tv": lambda: self._execute_control_device(
                    {**arguments, "domain": "media_player"}
                ),
                "set_speaker_volume": lambda: speaker_volume_tool.set_speaker_volume(
                    arguments, self.hass,
                    device_id=self._current_user_input.device_id if self._current_user_input else None,
                    room_player_mapping=self.room_player_mapping,
                ),
                "set_fan_speed": lambda: fan_speed_tool.set_fan_speed(arguments, self.hass),
                "set_white_noise_sound": lambda: white_noise_sound_tool.set_white_noise_sound(arguments, self.hass),
                "control_timer": lambda: timer_tool.control_timer(
                    arguments, self.hass,
                    device_id=self._current_user_input.device_id if self._current_user_input else None,
                    room_player_mapping=self.room_player_mapping
                ),
                "manage_list": lambda: self._execute_manage_list(arguments),
                "send_partner_message": lambda: partner_message_tool.send_partner_message(
                    arguments, self.hass, partner_map=PARTNER_MESSAGE_CONTACTS,
                ),
                "announce_on_speaker": lambda: announce_tool.announce_on_speaker(
                    arguments, self.hass,
                    room_player_mapping=self.room_player_mapping,
                    user_id=(
                        self._current_user_input.context.user_id
                        if self._current_user_input and self._current_user_input.context
                        else None
                    ),
                ),
                # Places (with notification post-processing)
                "find_nearby_places": lambda: places_tool.find_nearby_places(
                    arguments, self._session, self.google_places_api_key,
                    latitude, longitude
                ),
                # Camera via Frigate API + local vision LLM analysis
                "check_camera": lambda: camera_tool.check_camera(
                    arguments, self._session, self.frigate_url,
                    llm_base_url=self.vision_base_url,
                    llm_api_key=self.api_key,
                    llm_model=self.vision_model,
                    config_dir=self.hass.config.config_dir,
                ),
                # Web search
                "web_search": lambda: search_tool.web_search(
                    arguments, self._session, self.tavily_api_key
                ),
            }

            # Execute tool if it's in our handlers
            if tool_name in tool_handlers:
                result = await tool_handlers[tool_name]()

                # Apply notification post-processing if configured
                if self.notification_entities:
                    if tool_name == "find_nearby_places" and self.notify_on_places and result.get("places"):
                        await self._send_places_notification(result)
                    elif tool_name == "check_camera" and self.notify_on_camera and result.get("status") == "checked":
                        await self._send_camera_notification(result)
                    elif tool_name == "web_search" and self.notify_on_search and result.get("source_url"):
                        await self._send_search_notification(result)

                return result

            # Conditional tools (require configuration)
            if tool_name == "control_sofabaton":
                if not self.sofabaton_activities:
                    return {"error": "No SofaBaton activities configured"}
                return await sofabaton_tool.control_sofabaton(
                    self.hass, arguments, self.sofabaton_activities
                )

            # A start action this turn's tools never offered (no play/shuffle
            # was said). Same treatment as an unknown tool: an explicit error
            # the model relays, rather than running something not on offer.
            if not self._music_start_allowed and is_music_start_call(tool_name, arguments):
                _LOGGER.info(
                    "Music start not offered this turn (no play/shuffle): %s(%s) refused",
                    tool_name, arguments,
                )
                return {"error": MUSIC_START_NOT_OFFERED}

            if tool_name == "control_music":
                return await self._execute_control_music(arguments)

            if tool_name == "search_music":
                if not self._music_controller:
                    return {"error": "Music control not configured"}
                return await self._music_controller.search_catalog(
                    arguments.get("query", ""),
                    arguments.get("media_type", "track"),
                    arguments.get("artist", ""),
                )

            # Fall back to script execution
            if self.hass.services.has_service("script", tool_name):
                response = await self.hass.services.async_call(
                    "script", tool_name, arguments, blocking=True, return_response=True
                )
                if response:
                    script_entity = f"script.{tool_name}"
                    if isinstance(response, dict) and script_entity in response:
                        return response[script_entity]
                    return response
                return {"status": "success", "script": tool_name}

            # An unknown tool means the LLM hallucinated a function name (or the
            # prompt references a tool that no longer exists). Returning success
            # here made the model confirm actions that never ran — return an
            # explicit error so it tells the user it couldn't do it.
            _LOGGER.warning("Unknown tool '%s' called", tool_name)
            return {"error": f"Tool '{tool_name}' does not exist. Do not retry it."}

        except Exception as err:
            _LOGGER.error("Error executing tool %s: %s", tool_name, err, exc_info=True)
            return {"error": str(err)}
