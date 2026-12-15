"""Intent-based tool routing for PureLLM.

Classifies user utterances by intent using fast keyword matching,
then returns only the relevant tool subset. This dramatically reduces
token usage per LLM request (~3500 → ~200 tokens for tool definitions).
"""
from __future__ import annotations

import logging
from typing import Any

_LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Intent keyword patterns
# ---------------------------------------------------------------------------
# Each pattern is checked as a substring of the lowercased user text.
# Multi-word patterns naturally avoid false matches (e.g. "play " won't match
# "display").  If ANY pattern in a category matches, that intent is selected.
#
# Design principle: be INCLUSIVE. A false positive (extra tool sent) costs
# ~100 tokens. A false negative (missing the right tool) breaks the response.
# ---------------------------------------------------------------------------

_INTENT_PATTERNS: dict[str, list[str]] = {
    # Verbatim phone relay between household members (v7.67.0). Patterns are
    # addressing forms, NOT content words, because the message body is
    # arbitrary: "tell Elise I want to play later" also matches the music
    # intent on "play ", and that is fine — classify_intent returns a SET, so
    # both tool groups are offered and the model picks. What matters is that
    # send_partner_message is never the missing option.
    "partner_message": [
        "tell elise", "tell carlos", "tell my wife", "tell my husband",
        "text elise", "text carlos", "text my wife", "text my husband",
        "message elise", "message carlos", "message my wife",
        "message my husband", "send elise", "send carlos",
        "send a message to elise", "send a message to carlos",
        "let elise know", "let carlos know",
        "ask elise", "ask carlos",
    ],
    # Spoken relay — say it out loud in a room (v8.5.0). Patterns are the
    # LOCATION/out-loud forms, since the addressing forms above already pull in
    # the messaging group; "tell Carlos ... on the kitchen speaker" matches
    # both and the model chooses between two clearly-described tools. The bare
    # room words are intentionally NOT patterns here — "turn on the kitchen
    # lights" must not offer an announce tool.
    "announce": [
        "on the kitchen speaker", "on the living room speaker",
        "on the bedroom speaker", "on the nursery speaker",
        "on the bathroom speaker", "on the office speaker",
        "on the speaker", "over the speaker",
        "on speaker", "through the speaker", "on the intercom", "intercom",
        "announce", "announcement", "out loud", "aloud", "say it in the",
        "say out loud", "broadcast", "over the house", "in the house",
        "everywhere", "all the speakers", "every speaker", "whole house",
        "page the", "anuncia", "en voz alta", "por el altavoz",
    ],
    "music": [
        "play ", "shuffle", "pause", "resume", "skip",
        "next song", "previous song", "restart track",
        # Bare transport commands. These were falling through to NO-MATCH →
        # core bundle (which has no control_music) → the model improvised with
        # control_device({'device':'media_player'}) and skipped on a random
        # media_player entity in another room (2026-07-26). Note the old
        # " track " / " song " patterns require a TRAILING space, so the very
        # common "next track." / "skip this song." never matched.
        "next track", "previous track", "prev track",
        "last song", "last track", "go back a song", "go back a track",
        "skip back", "skip ahead", "skip this", "skip it", "next one",
        "restart the song", "restart the track", "play it again",
        "play that again", "replay", "start over", "from the top",
        "what song", "what's this song", "whats this song", "who is this",
        "what's playing", "whats playing", "now playing",
        " album", " artist", " song", " track",
        "music", "transfer to the", "transfer to my",
        "music volume", "the music volume",
        "raise the music", "lower the music",
        "turn up the music", "turn down the music",
        # Spanish
        "pon ", "reproduce", "pausa", "reanuda",
        "música", "musica", "canción", "cancion",
        "siguiente", "anterior",
    ],
    # Be generous here: a weather miss falls through to the core bundle, which
    # has NO weather tool, so the brain answers from training data — the exact
    # ungrounded failure the grounding rules exist to prevent. Patterns that
    # could collide with a device are anchored with spaces (" wind " must not
    # match "window"; "showers" must not match the bathroom shower).
    "weather": [
        "weather", " rain", "raining", "rainy", "forecast",
        "drizzl", "showers", "downpour", "pouring",
        "sunrise", "sunset", "sun time", "sun set", "sun rise",
        "outside temp", "temperature outside", "degrees outside",
        "hot outside", "cold outside", "hot out", "cold out",
        "warm out", "nice out", "chilly", "muggy",
        "how cold", "how hot", "how warm", "how humid",
        "sunny", "cloudy", "overcast", "snow", "sleet", "hail",
        "storm", "thunder", "lightning", "hurricane", "tropical",
        "humid", "dew point", "feels like out",
        "windy", " wind ", " winds", "wind speed", "gust",
        "uv index", "sunscreen", "sunburn",
        "umbrella", "need a jacket", "need a coat", "wear a jacket",
        "weather alert", "weather warning", "storm warning",
        "freeze", "freezing", "frost",
        # Spanish (2026-11-30): weather had NO Spanish patterns, so "¿qué
        # temperatura hace afuera?" matched only thermostat ("temperatura")
        # and the model never saw get_weather_forecast — it returned nothing
        # ("Sorry, the LLM failed to respond") or web-searched the wrong city.
        # "tiempo" alone means time ("todo el tiempo") — phrase-anchored only.
        # "afuera" also matches camera's "alguien afuera"; intents are
        # unioned, so check_camera survives and the forecast tool is extra.
        "clima", "pronóstico", "pronostico",
        "qué tiempo", "que tiempo", "tiempo hace", "tiempo va a",
        "afuera", "temperatura exterior",
        "hace frío", "hace frio", "hace calor",
        "lluvia", "llueve", "lloviendo", "llover", "va a llover",
        "tormenta", "huracán", "huracan", "nublado", "soleado",
        "nieve", "nevando", "humedad", " viento", "paraguas", "sombrilla",
    ],
    "thermostat": [
        "thermostat", " ac", "a.c.", "a/c",
        "air condition", "hvac",
        "raise the temp", "lower the temp",
        "turn up the", "turn down the",
        "set it to", "degrees",
        "heat mode", "cool mode",
        # Indoor-temperature questions (2026-10-27): "what's the temperature
        # inside" only matched device_status's generic "what's the ", so the
        # model never saw control_thermostat. About half the time it called
        # web_search("indoor temperature sensor home assistant") instead —
        # a 4-6 s Tavily round trip, a search push to both phones, and "I
        # don't have an indoor sensor". Anchored to inside/indoor/house/here
        # so "temperature outside" stays weather-only; intents are unioned,
        # so "how warm is it inside" keeps get_weather_forecast too.
        "temperature inside", "temperature in here", "temperature in the house",
        "inside temp", "indoor temp", "temp inside", "temp in here",
        "house temp", "home temp", "room temp",
        "warm in here", "cold in here", "hot in here",
        "warm inside", "cold inside", "hot inside",
        # "how warm is it inside" — the adjective and "inside" are split.
        " is it inside", " is it in here", " is it in the house",
        # Spanish
        "termostato", "aire acondicionado",
        "grados", "temperatura",
        "sube la temperatura", "baja la temperatura",
    ],
    "camera": [
        "camera",
        "anyone outside", "anyone on the", "someone on the",
        "someone outside", "is there anyone", "is anyone",
        # Outdoor camera zones as bare nouns: they subsume the old
        # "check the driveway" / "what's on the driveway" / "check the
        # back yard" entries. Without them "is there a car in the driveway"
        # NO-MATCHed, never saw check_camera, and the model tried
        # check_device_status('driveway') -> "recording" -> gave up after
        # 3 iterations (2026-09-27). A light phrasing like "turn on the
        # driveway lights" also matches "device", so the model still sees
        # control_device; this only adds check_camera to what it can pick.
        "driveway", "back yard", "backyard", "front yard", "porch",
        "check the front door", "check front door", "check the side gate",
        # Presence questions anchored on a location ("... at the door",
        # "... in the yard"). Bare "somebody"/"a car" would pull chitchat
        # ("somebody told me", "buying a car") into a forced camera check.
        "someone at the", "anyone at the", "somebody at the", "anybody at the",
        "someone in the", "anyone in the", "somebody in the", "anybody in the",
        "package", "delivered", "delivery",
        "check the nursery", "check the sala", "check the kitchen",
        "what's happening on", "whats happening on",
        "what's going on", "whats going on outside",
        "nursery cam", "sala cam", "kitchen cam",
        # Spanish
        "cámara", "camara", "hay alguien", "alguien en", "alguien afuera",
        "paquete", "patio",
    ],
    "sports": [
        " game", "score", " nfl", " nba", " mlb", " nhl", " mls",
        "ufc", "fight card", "premier league", "champions league",
        "la liga", "standings",
        "heat play", "dolphins", "marlins", "panthers",
        "inter miami", "hurricanes",
        # Postseason terms — without these, "what is the X playoff series at?"
        # only matches the greedy "what is the " in knowledge intent and the
        # sports tool never gets exposed.
        " playoff", " series", " seed", "semifinal",
        # " final " needs the trailing space: bare " final" would match
        # " finally", which is common chitchat and would pull a chat turn
        # into the smart-home prompt.
        "conference final", " final ", " finals",
    ],
    "timer": [
        # "timer" alone covers "set a timer" / "<unit> timer" / "timers".
        "timer", "countdown",
    ],
    "list": [
        " list", "shopping", "grocery", "to-do", "todo",
        "add to my", "add it to",
        # Bare "add <item>" / "remove <item>" (2026-10-21): "Add Old Bay
        # seasoning." NO-MATCHed, the core bundle has no manage_list, and the
        # model replied "Added 'Old Bay seasoning' to the Shopping list" with no
        # tool call. Space-anchored on BOTH sides so "adding", "address" and
        # "removal" cannot match. Intents are unioned, so "add 10 minutes to the
        # timer" keeps the timer tools and only gains manage_list.
        " add ", " remove ",
        # Named household lists (todo.costco / todo.amazon, added 2026-08-11)
        # so phrasing that omits the word "list" ("add batteries to amazon")
        # still routes to manage_list.
        "costco", "amazon",
    ],
    "calendar": [
        # " event " is space-anchored on BOTH sides so "eventually" cannot
        # match; the haystack is padded (" {text} ") so it still hits a
        # sentence-final "do i have an event". " events" stays because the
        # trailing "s" defeats the closing space.
        "calendar", " event ", " events", "schedule", "appointment",
        "birthday",
        "what's on my", "whats on my", "what do i have",
        "holiday", "next holiday",
    ],
    "places": [
        "nearest ", "closest ", "find a ",
        "near me", "nearby",
        "gas station", "pharmacy", "cvs", "walgreens",
    ],
    "knowledge": [
        "who is ", "who was ", "what is a ", "what is the ",
        "how old is", "wikipedia", "tell me about ",
    ],
    "datetime": [
        "what time", "what day", "what date",
        "today's date", "todays date",
        "what's today", "whats today",
        # Spanish
        "qué hora", "que hora", "qué día", "que dia",
        "qué fecha", "que fecha",
    ],
    "device": [
        "turn on", "turn off", "toggle",
        "launch ",
        # Covers light/lights/lighting and every "<room> light" phrasing,
        # replacing the per-room entries. " light " is anchored on BOTH
        # sides: bare " light" also matches " lighter" and " lightning",
        # which would drag chitchat and weather turns into the smart-home
        # prompt. The haystack is padded, so " light " still hits a
        # sentence-final "turn on the kitchen light".
        " light ", " lights", " lighting",
        "lock", "unlock",
        " fan", "switch",
        "vacuum",
        # Singular forms only: the match is a substring test, so "shade"
        # covers "shades" but not the reverse. Listing only the plurals
        # meant "set the living room shade to ninety percent" NO-MATCHed
        # and fell to the conversational path, which answered "Done --"
        # without calling control_device (2026-08-23). Same plural/singular
        # trap the v8.6.0 timer regexes had, mirrored.
        "blind", "shade", "curtain", "drape", "roller",
        " dim", "brightness",
        "open the", "close the",
        "garage door", "mailbox",
        "front door", "back door", "side gate",
        "purifier", "diffuser",
        # LG ThinQ washer/dryer. Singular forms subsume the plurals, and
        # these carry both control_device (switch.washer_power) and
        # check_device_status (the Time Remaining / Current status
        # sensors). Without them "how much time is left on the washer"
        # NO-MATCHed outright (2026-08-27).
        " dryer", " washer", "washing machine", " laundry",
        "white noise", "sound machine", "noise machine",
        "ruido blanco", "máquina de ruido", "maquina de ruido",
        " tv", "television", "apple tv", "roku", "fire stick",
        # Living-room AVR (media_player.pioneer_zone_1, alias "Receiver").
        # Without the noun, "raise the receiver volume" / "set the receiver to
        # 50% volume" NO-MATCHed: the core bundle carries control_music, and
        # the model coin-flipped between control_device(receiver) and
        # control_music(set_volume), which changes the MA player in the room
        # that heard the request, not the receiver (2026-12-14). Only
        # "mute the receiver" worked, via "mute the". "wide receiver"
        # (football) also matches; it already pulls sports, and intents
        # are unioned, so that turn only gains the device tools.
        "receiver", "pioneer",
        # Volume with no device named: "lower the volume", "raise the volume",
        # "turn up the volume" (that one only hit thermostat's "turn up the")
        # all NO-MATCHed or mis-routed. "the volume" covers every verb;
        # " volume to " covers "set volume to 30" / "receiver volume to 40".
        "the volume", " volume to ",
        "pause the", "resume the", "mute the", "unmute the",
        "volume up", "volume down",
        "set volume", "set the volume", "speaker volume", "voice volume",
        "your volume", "raise your", "lower your",
        "louder", "quieter", "speak up",
        # Spanish (household speaks Spanish to HA; STT emits accented text)
        "enciende", "prende ", "apaga", "apagas",
        " luz", "luces",
        "ventilador", "aspiradora",
        "persiana", "cortina",
        "abre la", "abre el", "cierra la", "cierra el",
        "cierra con llave", "pon el seguro",
        "sube el volumen", "baja el volumen", "silencia",
        "más fuerte", "mas fuerte", "más alto", "mas alto",
        "televisión",
    ],
    "device_status": [
        "is the ", "is my ", "status of",
        "are the ", "check the lock", "check the door",
        "check the gate", "check the garage",
        "check the mailbox",
        "locked", "unlocked", "open or closed",
        " status", "what's the ", "whats the ",
    ],
    "search": [
        "search for", "search the web", "look up",
        "latest news", "current news",
    ],
    "sofabaton": [
        "sofabaton",
        "watch ", "start watching",
    ],
    "plants": [
        " plant",
        "moisture", " soil ",
        "watering", "watered",
        "need water", "needs water", "need watering",
        # " dry " is anchored on BOTH sides: bare " dry" also matches
        # " dryer" and " drying", which sent every laundry question
        # ("how much time is left on the dryer") into the plants intent —
        # the model only ever saw check_plant_status and answered "I don't
        # have a dryer connected" (2026-08-27). The haystack is padded, so
        # " dry " still hits a sentence-final "are my plants dry", and the
        # depunct pass keeps "is my plant dry?" working. Plant phrasings
        # that use "drying" are still covered by " plant".
        "thirsty", " dry ", " wet",
        "hydrated", "hydration",
        "overwater", "underwater", "drown",
        " dli",
    ],
}

# Map intent categories → tool function names
_INTENT_TO_TOOLS: dict[str, list[str]] = {
    "music": ["control_music", "search_music", "set_white_noise_sound"],
    "weather": ["get_weather_forecast"],
    "thermostat": ["control_thermostat"],
    "camera": ["check_camera"],
    "sports": [
        "get_sports_info", "get_ufc_info",
        "check_league_games", "list_league_games",
    ],
    "timer": ["control_timer"],
    "list": ["manage_list"],
    "calendar": ["get_calendar_events"],
    "places": ["find_nearby_places"],
    "knowledge": ["calculate_age", "get_wikipedia_summary"],
    "datetime": ["get_current_datetime"],
    "device": ["control_device", "control_tv", "check_device_status", "set_speaker_volume", "set_fan_speed", "set_white_noise_sound"],
    "device_status": ["check_device_status"],
    "search": ["web_search"],
    "sofabaton": ["control_sofabaton", "control_device"],
    "plants": ["check_plant_status"],
    # The two relay channels always travel together: whichever intent matched,
    # the model must be able to see both the phone one and the out-loud one, or
    # it will deliver on the only channel it was given (2026-08-20).
    "partner_message": ["send_partner_message", "announce_on_speaker"],
    "announce": ["announce_on_speaker", "send_partner_message"],
}

# Tools that are always included regardless of matched intent.
# - get_current_datetime: tiny (~30 tokens).
# - web_search: the universal escape hatch (~100 tokens). Grounding rules
#   forbid answering from training data, so when a dedicated tool errors or
#   comes up empty (e.g. an unmapped league), the model MUST be able to
#   escalate to web_search — even when no "search" keyword matched.
_ALWAYS_INCLUDE = {"get_current_datetime", "web_search", "report_garbled_speech"}

# Imperative openers that mark an utterance as a complete command. When one of
# these is the FIRST word, report_garbled_speech is withheld from the toolset:
# a sentence that opens with a clear action verb is by definition not a
# truncated fragment, so the escape hatch has no legitimate use — yet the
# model would still sometimes take it when a proper noun later in the sentence
# looked misheard ("Play is it my love by oh he did", band "Oh He Dead",
# 2026-07-29). Withholding the tool here keeps the decision entirely with the
# model among its REAL tools — the same exposure-shaping this router already
# does for every intent — rather than second-guessing its output after the
# fact. Fragments keep the tool: "the master bedroom shade", "itchen lights"
# and bare "play the"-style stubs (fewer than 3 words) open with none of these
# or are too short.
_COMMAND_OPENERS = frozenset({
    "play", "put", "turn", "set", "open", "close", "stop", "pause", "resume",
    "skip", "shuffle", "dim", "brighten", "lock", "unlock", "start", "cancel",
    "add", "remove", "delete", "lower", "raise", "mute", "unmute",
    "tell", "show", "check", "search", "find", "remind", "wake", "arm",
    "disarm", "enable", "disable", "restart", "switch",
})


def _garble_tool_offered(user_text: str | None) -> bool:
    """Should report_garbled_speech be in the toolset for this utterance?"""
    if not user_text:
        return True
    words = user_text.strip().lower().split()
    if len(words) < 3:
        return True  # short stubs ("play the") are exactly what the tool is for
    return words[0].strip(".,!?'\"") not in _COMMAND_OPENERS

# ---------------------------------------------------------------------------
# Music STARTS only on "play" / "shuffle" (Carlos, 2026-12-06)
# ---------------------------------------------------------------------------
# "Turn on the Christmas tree music" — a switch named "Christmas Tree Music",
# exposed and correctly named — matched device + music, the model was handed
# both tool groups, and 3/3 times it called search_music("Christmas tree") and
# started a Christmas playlist in the kitchen. control_device was never
# called, so the entity matcher never even ran.
#
# The rule he set: music starts ONLY when the user says play or shuffle.
# control_music is one tool for both starting music and transport
# (stop/pause/skip), so it cannot simply be withheld — "stop the music" has
# neither word. Instead, on a turn without a start word:
#   * search_music is not offered, and
#   * control_music is offered in a transport-only shape: no play/shuffle
#     action, no query/artist/album/media_uri fields.
# Same exposure-shaping as everything else in this router — the model still
# decides, among tools that can only do what this turn is allowed to do.
# Nothing is vetoed after the fact.
#
# Whole-word match on the depunctuated text: "display", "playlist", "playing"
# and "replay" are not start words ("replay" is restart_track, which the
# transport shape keeps). "pon" / "reproduce" are the Spanish "play".
_MUSIC_START_WORDS = frozenset({"play", "shuffle", "pon", "reproduce"})

_MUSIC_START_ACTIONS = frozenset({"play", "shuffle"})
_MUSIC_START_PARAMS = frozenset({"media_type", "query", "album", "artist", "media_uri"})

_TRANSPORT_ONLY_DESCRIPTION = (
    "Controls music that is ALREADY playing. {rooms}"
    "This turn it can only pause, resume, stop, skip, restart, transfer, "
    "report what is playing, or change the music volume — it CANNOT start "
    "music: the user starts music only by saying 'play' or 'shuffle', and "
    "did not. A request to turn a named device on or off is control_device, "
    "even when the device's name contains the word 'music'. "
    "skip_previous ← 'previous track', 'previous song', 'go back', 'skip back', 'last song'. "
    "skip_next ← 'next', 'next track', 'next song', 'skip', 'skip ahead', 'skip this'. "
    "restart_track ← 'restart', 'restart the song', 'replay', 'from the top', 'start over'. "
    "pause ← 'pause', 'pause the music', 'hold the music'. "
    "resume ← 'resume', 'unpause', 'continue the music'. "
    "NEVER for a named TV/video device: 'pause/resume/stop the Shield', 'the TV', "
    "'the Apple TV' → control_tv, not control_music. "
    "stop ← 'stop', 'stop the music', 'shut the music off'. "
    "what_playing ← 'what's playing', 'what song is this', 'who is this'. "
    "transfer ← 'move it to X', 'send it to X'. "
    "room is OPTIONAL — default is the speaker that heard the request; pass "
    "room ONLY when the user explicitly names a different one."
)


# Appended to the system prompt on a music-intent turn with no start word.
# Withholding the start tools alone left the model guessing what the request
# meant: replayed against the live brain, "Turn on the Christmas tree music"
# reached control_device 3/5 and fell back to web_search 2/5. With the rule
# stated it was 8/8, "turn off the Christmas tree music" 5/5, and plain
# "turn off the music" still stopped playback 5/5 (an earlier wording without
# the plain-'the music' sentence sent that one to control_device 3/3).
MUSIC_START_RULE_NOTE = (
    "\n\nMUSIC RULE: music is started ONLY when the user says 'play' or "
    "'shuffle'. This request has neither word, so it is NOT asking to start "
    "music, and no tool here can start it. When it asks to turn ON something, "
    "or names a specific thing ('the Christmas tree music', 'the music box'), "
    "that thing is a device — call control_device with the name exactly as "
    "the user said it, even when the name contains the word 'music'. Plain "
    "'the music' with no other name ('turn off the music', 'stop the music', "
    "'turn the music down') means the music already playing — control_music. "
    "Never use web_search for this request."
)

# Returned to the model when it calls a music start action that this turn's
# tools did not offer (the brain does not strictly enforce the offered enum).
MUSIC_START_NOT_OFFERED = (
    "Nothing was played: music starts only when the user says 'play' or "
    "'shuffle', and this request had neither. If the user named a device, "
    "use control_device; otherwise tell them to say 'play' or 'shuffle'."
)


def is_music_start_call(tool_name: str, arguments: dict[str, Any] | None) -> bool:
    """Is this tool call one that starts music playback?"""
    if tool_name == "search_music":
        return True
    return (
        tool_name == "control_music"
        and str((arguments or {}).get("action", "")).lower() in _MUSIC_START_ACTIONS
    )


def music_start_requested(*texts: str | None) -> bool:
    """True when any of the texts contains a music start word as a whole word."""
    for text in texts:
        if not text:
            continue
        words = f" {text.lower()} ".translate(_CLAUSE_PUNCT).split()
        if any(word.strip("'") in _MUSIC_START_WORDS for word in words):
            return True
    return False


def _transport_only_music_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """control_music without any way to start playback. Never mutates `tool`."""
    function = tool.get("function", {})
    parameters = function.get("parameters", {})
    properties = {
        name: spec for name, spec in parameters.get("properties", {}).items()
        if name not in _MUSIC_START_PARAMS
    }
    action = properties.get("action")
    if isinstance(action, dict) and isinstance(action.get("enum"), list):
        properties["action"] = {
            **action,
            "enum": [a for a in action["enum"] if a not in _MUSIC_START_ACTIONS],
        }
    # Carry the configured room list over from the full description.
    full = function.get("description", "")
    start = full.find("Rooms: ")
    end = full.find(". ", start) if start != -1 else -1
    rooms = f"{full[start:end]}. " if end != -1 else ""
    return {
        **tool,
        "function": {
            **function,
            "description": _TRANSPORT_ONLY_DESCRIPTION.format(rooms=rooms),
            "parameters": {**parameters, "properties": properties},
        },
    }


def _shape_music_tools(
    tools: list[dict[str, Any]],
    user_text: str | None,
    context_text: str | None,
) -> list[dict[str, Any]]:
    """Withhold the ability to START music unless a start word was said."""
    if user_text is None or music_start_requested(user_text, context_text):
        return tools
    shaped: list[dict[str, Any]] = []
    changed = False
    for tool in tools:
        name = tool.get("function", {}).get("name")
        if name == "search_music":
            changed = True
            continue
        if name == "control_music":
            changed = True
            tool = _transport_only_music_tool(tool)
        shaped.append(tool)
    if changed:
        _LOGGER.info(
            "PureLLM intent-router: no play/shuffle → music is transport-only "
            "(search_music withheld, control_music cannot start playback)"
        )
    return shaped


# Fallback bundle used when NO intent matches.
#
# Previously a no-match sent the ENTIRE catalog (~3500 tokens, 24 tools). That
# is the exact condition that produced the v7.61.0 "brain loops": with every
# tool in front of it and no clear intent, the model would either monologue or
# pick a wrong tool and burn a full extra round-trip.
#
# Instead send a small core: the two things an unclassified utterance is most
# likely to actually want (device control / device state), plus the always-on
# escape hatches. ~1400 tokens instead of ~3500.
#
# Losing niche tools on a no-match is acceptable because web_search is always
# present — the model can still ground an off-topic question rather than
# hallucinate. If this proves too tight, widen this set, do NOT go back to
# sending everything.
_CORE_FALLBACK_TOOLS = {
    "control_device",
    "check_device_status",
    # control_music MUST be here. Without it, any music utterance the keyword
    # patterns miss ("next track.") reaches the model with control_device as
    # the only plausible tool — and the model dutifully calls
    # control_device({'device': 'media_player', 'action': 'next'}), which
    # fuzzy-matches some unrelated media_player entity and skips a track in
    # the wrong room (2026-07-26: kitchen "next track" skipped on the master
    # bathroom Voice satellite). The router must never make a wrong tool the
    # only option for a whole intent class.
    "control_music",
    # Same reasoning for TV transport: a "pause the shield" that misses the
    # keyword patterns must never see control_music as its only pause tool.
    "control_tv",
} | _ALWAYS_INCLUDE

# If the full catalog is already at or under this size, filtering buys nothing
# and only costs KV prefix-cache reuse — send everything instead.
_MIN_CATALOG_FOR_FALLBACK_FILTER = 8

# Running match-rate counters. Purely observational: they tell us how often the
# fallback path actually fires in real use, which is the input to deciding
# whether the keyword patterns need widening. Reset on HA restart.
_STATS = {"matched": 0, "unmatched": 0}


# Clause punctuation, flattened to whitespace for a SECOND matching pass.
#
# Many patterns above are space-anchored (" event ", " light ", " wind ",
# " final ") because the bare word would match inside a longer one
# ("eventually", "lighter", "window", "finally"). A comma or question mark
# sitting exactly where the anchoring space should be defeats them:
# "turn on the light, please" and "do i have an event?" both missed.
#
# Apostrophes, hyphens and slashes are deliberately NOT here. They join words
# rather than end them, so flattening them would invent boundaries that are
# not there ("light-hearted" would start matching " light ") and would break
# the patterns that contain them ("what's on my", "to-do", "a.c.", "a/c").
_CLAUSE_PUNCT = str.maketrans({c: " " for c in '.,!?;:"“”«»()[]{}…—–'})


def _depunctuated(padded: str) -> str | None:
    """Padded text with clause punctuation flattened to single spaces.

    Returns None when the text holds no clause punctuation, so the caller can
    skip a second pass over every pattern — the common case on voice input,
    which arrives unpunctuated.
    """
    flattened = padded.translate(_CLAUSE_PUNCT)
    if flattened == padded:
        return None
    return f" {' '.join(flattened.split())} "


def classify_intent(user_text: str) -> set[str]:
    """Classify user text into intent categories using keyword matching.

    Returns a set of matched intent category names.
    Empty set = no match → caller should fall back to all tools.

    Each pattern is tried against the raw padded text FIRST, then against the
    punctuation-flattened variant. Raw-first makes the second pass purely
    additive: anything that matched before still matches, and the patterns
    that themselves contain punctuation keep working.
    """
    text = f" {user_text.lower().strip()} "
    depunct = _depunctuated(text)
    matched: set[str] = set()

    for intent, patterns in _INTENT_PATTERNS.items():
        for pattern in patterns:
            if pattern in text or (depunct is not None and pattern in depunct):
                matched.add(intent)
                break

    return matched


def _match_rate() -> str:
    """Format the running intent match rate for log output."""
    total = _STATS["matched"] + _STATS["unmatched"]
    if not total:
        return "n/a"
    return f"{_STATS['matched']}/{total} ({100 * _STATS['matched'] // total}%)"


def filter_tools_by_intent(
    all_tools: list[dict[str, Any]],
    intents: set[str],
    user_text: str | None = None,
    context_text: str | None = None,
) -> list[dict[str, Any]]:
    """Filter tool definitions to only those matching classified intents.

    On no-match, falls back to a small core bundle rather than the full
    catalog. Pass user_text to have unmatched utterances logged so the
    keyword patterns can be grown from real usage.

    Whatever the intent, music can only be STARTED when user_text says play
    or shuffle (see _MUSIC_START_WORDS). context_text is the request a
    follow-up reply answers ("Play jazz" → "Which room?" → "Kitchen"), so the
    reply keeps the tools its own request earned.
    """
    return _shape_music_tools(
        _filter_tools_by_intent(all_tools, intents, user_text),
        user_text, context_text,
    )


def _filter_tools_by_intent(
    all_tools: list[dict[str, Any]],
    intents: set[str],
    user_text: str | None = None,
) -> list[dict[str, Any]]:
    """Intent filtering proper — see filter_tools_by_intent."""
    # Complete commands never see the garble escape hatch (see _COMMAND_OPENERS).
    # Filtering the source list here covers every return path below.
    if not _garble_tool_offered(user_text):
        _LOGGER.info(
            "PureLLM intent-router: command opener %r → report_garbled_speech withheld",
            (user_text or "").strip().split()[0].lower(),
        )
        all_tools = [
            tool for tool in all_tools
            if tool.get("function", {}).get("name") != "report_garbled_speech"
        ]

    if not intents:
        _STATS["unmatched"] += 1

        # Catalog already small — filtering costs prefix-cache reuse for no gain.
        if len(all_tools) <= _MIN_CATALOG_FOR_FALLBACK_FILTER:
            _LOGGER.info(
                "PureLLM intent-router: NO-MATCH utterance=%r → sending all %d "
                "tools (catalog at/below %d, not worth filtering) [match rate %s]",
                user_text, len(all_tools), _MIN_CATALOG_FOR_FALLBACK_FILTER,
                _match_rate(),
            )
            return all_tools

        filtered = [
            tool for tool in all_tools
            if tool.get("function", {}).get("name") in _CORE_FALLBACK_TOOLS
        ]

        # Defensive: if feature gating stripped the core bundle down to nothing,
        # a toolless request would make the model answer ungrounded. Send the
        # full catalog rather than no tools at all.
        if not filtered:
            _LOGGER.warning(
                "PureLLM intent-router: NO-MATCH utterance=%r → core bundle "
                "resolved to 0 tools, falling back to all %d",
                user_text, len(all_tools),
            )
            return all_tools

        _LOGGER.info(
            "PureLLM intent-router: NO-MATCH utterance=%r → core bundle "
            "%d/%d tools (%s) [match rate %s]",
            user_text, len(filtered), len(all_tools),
            ", ".join(sorted(t["function"]["name"] for t in filtered)),
            _match_rate(),
        )
        return filtered

    _STATS["matched"] += 1

    # Collect tool names for matched intents
    needed: set[str] = set(_ALWAYS_INCLUDE)
    for intent in intents:
        needed.update(_INTENT_TO_TOOLS.get(intent, []))

    filtered = [
        tool for tool in all_tools
        if tool.get("function", {}).get("name") in needed
    ]

    _LOGGER.info(
        "PureLLM intent-router: MATCH %s → %d/%d tools (%s) [match rate %s]",
        sorted(intents), len(filtered), len(all_tools),
        ", ".join(sorted(needed)),
        _match_rate(),
    )
    return filtered
