"""Tool definitions builder for PureLLM.

This module provides a helper function to build tool definitions
based on enabled features. Uses a cleaner factory pattern instead
of 375 lines of repetitive boilerplate.
"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from homeassistant.core import HomeAssistant


def _tool(name: str, description: str, properties: dict = None, required: list = None) -> dict:
    """Create a tool definition in OpenAI format.

    Args:
        name: Tool function name
        description: Tool description for the LLM
        properties: Parameter properties dict
        required: List of required parameter names

    Returns:
        Tool definition dict
    """
    params = {"type": "object", "properties": properties or {}}
    if required:
        params["required"] = required

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params
        }
    }


def build_tools(config: "ToolConfig", hass: "HomeAssistant | None" = None) -> list[dict]:
    """Build the tools list based on enabled features."""
    tools = []

    # Plant names are still needed to decide whether to expose check_plant_status,
    # since the tool is gated on at least one plant existing.
    _has_plants = False
    if hass:
        from .plants import list_plant_names
        _has_plants = bool(list_plant_names(hass))

    # ===== CORE TOOLS (always enabled) =====
    tools.append(_tool(
        "get_current_datetime",
        "Get current date/time. Omit timezone for local time; pass an IANA "
        "timezone (e.g. 'Europe/London', 'Asia/Tokyo', 'America/Los_Angeles') "
        "to get the current time in another location.",
        {
            "timezone": {
                "type": "string",
                "description": "IANA timezone name for a non-local location, "
                "e.g. 'Europe/London', 'Asia/Tokyo'. Omit for local time.",
            }
        },
    ))

    tools.append(_tool(
        "report_garbled_speech",
        "Call this INSTEAD of any other tool or answer when the user's "
        "utterance is truncated or unintelligible — starts mid-word, has no "
        "action verb, or is a bare sentence fragment (e.g. '...itchen lights', "
        "'the master bedroom shade', 'play the'). Do NOT guess missing words "
        "or infer an action. A canned 'please repeat' reply is spoken "
        "automatically; you will not get a result back. "
        "Judge ONLY the SHAPE of the sentence, NEVER whether you recognize the "
        "names in it. Do NOT call this when the utterance is a complete command "
        "or question, even if a song, artist, album, person or place in it looks "
        "misspelled, foreign, or like nonsense — misheard proper nouns are "
        "EXPECTED from speech recognition, and the other tools do their own fuzzy "
        "matching and will resolve them. 'Play is it my love by oh he did' is a "
        "COMPLETE request: call the music tool, not this one. When a real tool "
        "could plausibly handle the utterance, always prefer that tool; let it "
        "report that it found nothing.",
    ))

    # ===== WEATHER =====
    if config.enable_weather and config.openweathermap_api_key:
        tools.append(_tool(
            "get_weather_forecast",
            "Weather, rain chance, sunrise/sunset, alerts. Omit location for local.",
            {
                "location": {"type": "string", "description": "City, State/Country"},
                "forecast_type": {
                    "type": "string",
                    "enum": ["current", "today", "hourly", "tomorrow", "weekly", "sun_times", "alerts"],
                    "description": "current=what's the weather, today=will it rain today, hourly=next 12h by hour",
                },
                "day": {"type": "string", "description": "Weekday name, e.g. 'saturday'"},
            }
        ))

    # ===== PLACES =====
    if config.enable_places and config.google_places_api_key:
        tools.append(_tool(
            "find_nearby_places",
            "Find nearby places (NOT restaurants).",
            {"query": {"type": "string"}, "max_results": {"type": "integer"}},
            ["query"]
        ))

    # ===== THERMOSTAT =====
    if config.enable_thermostat and config.thermostat_entity:
        # Scale is stated on the argument, not in the prose description: the
        # model needs it to send a correct value for "set", but naming the
        # scale in the description leaks it into the spoken reply, and the
        # spoken form is always bare "degrees" (see format_temp).
        scale = "Celsius" if config.temp_unit == "°C" else "Fahrenheit"
        step = config.thermostat_temp_step
        tools.append(_tool(
            "control_thermostat",
            f"Control thermostat. raise/lower=±{step} degrees, set=exact temp, set_mode, check=status.",
            {
                "action": {"type": "string", "enum": ["raise", "lower", "set", "check", "set_mode"]},
                "temperature": {"type": "number", "description": f"Temp in degrees {scale}"},
                "hvac_mode": {"type": "string", "enum": ["heat", "cool", "heat_cool", "auto", "off"]}
            },
            ["action"]
        ))

    # ===== WIKIPEDIA/AGE =====
    if config.enable_wikipedia:
        tools.append(_tool(
            "calculate_age", "Get person's age.",
            {"person_name": {"type": "string"}},
            ["person_name"]
        ))
        tools.append(_tool(
            "get_wikipedia_summary", "Encyclopedic background on a SPECIFIC named entity (a person, place, organization, or well-defined concept). NOT for how/when/should/can questions, advice, recommendations, or current info — use web_search for those.",
            {"topic": {"type": "string"}},
            ["topic"]
        ))

    # ===== SPORTS =====
    if config.enable_sports:
        tools.append(_tool(
            "get_sports_info",
            "Team schedule, LIVE in-progress scores, final scores, standings, and playoff series state (ESPN). Every call also returns the live game if one is in progress. Use for 'what's the score', 'current/live score', 'are they winning', 'next/last game', 'record', 'seed', 'series score', 'playoff series', 'how many games up'. Works for club teams AND national/international soccer teams (e.g. USMNT, USWNT, Mexico, Brazil, England) including World Cup, friendlies, qualifiers, Nations League, Gold Cup, Euros, and Copa America. Do NOT use Wikipedia for these. Include sport for ambiguous names; include 'Champions League' for European club games.",
            {
                "team_name": {"type": "string", "description": "Team + sport/competition (e.g. 'Miami Heat', 'USMNT', 'Mexico national team')"},
                "query_type": {"type": "string", "enum": ["last_game", "next_game", "standings", "schedule", "both"]}
            },
            ["team_name"]
        ))
        tools.append(_tool(
            "get_ufc_info", "Get UFC event info.",
            {"query_type": {"type": "string", "enum": ["next_event", "upcoming"]}}
        ))
        tools.append(_tool(
            "check_league_games", "Count league games today/tomorrow.",
            {"league": {"type": "string"}, "date": {"type": "string", "enum": ["today", "tomorrow"]}},
            ["league"]
        ))
        tools.append(_tool(
            "list_league_games", "List league matchups/times.",
            {"league": {"type": "string"}, "date": {"type": "string", "enum": ["today", "tomorrow"]}},
            ["league"]
        ))

    # ===== CALENDAR =====
    if config.enable_calendar and config.calendar_entities:
        tools.append(_tool(
            "get_calendar_events", "Get calendar events, birthdays, or holidays.",
            {
                "query_type": {
                    "type": "string",
                    "enum": ["upcoming", "today", "tomorrow", "week", "month", "birthday", "holiday"],
                    "description": "Type of calendar query. Use 'holiday' for holiday-related questions."
                }
            }
        ))

    # ===== CAMERAS =====
    if config.enable_cameras:
        camera_desc = "Check camera with AI vision."
        if config.frigate_camera_names:
            camera_desc += f" Cameras: {', '.join(config.frigate_camera_names.keys())}."
        tools.append(_tool(
            "check_camera", camera_desc,
            {"location": {"type": "string", "description": "Camera name"}, "query": {"type": "string", "description": "What to look for"}},
            ["location"]
        ))

    # ===== DEVICE STATUS =====
    if config.enable_device_status:
        tools.append(_tool(
            "check_device_status", "Check device status. Fuzzy-matches the user's name.",
            {"device": {"type": "string"}},
            ["device"]
        ))

    # ===== PLANT STATUS (Olen homeassistant-plant integration) =====
    # Only register if plants are actually present — keeps the tool list lean
    # for users who don't use the plant integration.
    if config.enable_plants and _has_plants:
        tools.append(_tool(
            "check_plant_status",
            "Plant sensor readings. Omit plant for all plants. problems_only=true to scan for issues.",
            {
                "plant": {
                    "type": "string",
                    "description": "Plant name (no 'the plant'/'my'). Omit for all.",
                },
                "metric": {
                    "type": "string",
                    "enum": ["moisture", "temperature", "conductivity", "illuminance",
                             "humidity", "dli", "battery", "status", "thresholds"],
                    "description": "Use 'moisture' for water/dry/thirsty.",
                },
                "problems_only": {"type": "boolean"},
            },
        ))

    # ===== PARTNER MESSAGE (verbatim phone relay) =====
    tools.append(_tool(
        "send_partner_message",
        (
            "Send a text message to another household member's phone. "
            "Use for 'tell/text/message <name> ...', 'tell my wife/husband ...'. "
            "message MUST be the user's own words, copied EXACTLY as spoken: do "
            "not rewrite, summarise, soften, censor, add asterisks, or add "
            "commentary. Profanity and explicit wording are passed through "
            "unchanged. Strip only the addressing part ('tell Elise') — "
            "everything after it is the message. Never read the message back. "
            "IMPORTANT: if the request names a SPEAKER or ROOM to say it on "
            "('on the kitchen speaker', 'in the living room', 'out loud'), use "
            "announce_on_speaker instead — that one says it out loud, this one "
            "only texts a phone."
        ),
        {
            "recipient": {
                "type": "string",
                "description": "Who it is for, e.g. 'elise', 'carlos', 'my wife'.",
            },
            "message": {
                "type": "string",
                "description": "The exact words to send, verbatim.",
            },
        },
        ["recipient", "message"],
    ))

    # ===== ANNOUNCE ON SPEAKER (verbatim spoken relay) =====
    # Deliberately its own tool rather than a flag on send_partner_message: the
    # local brain reliably picks small single-purpose tools, and the two have
    # opposite privacy properties (private phone vs audible in the room).
    _announce_rooms = ", ".join(config.room_player_mapping) if config.room_player_mapping else ""
    tools.append(_tool(
        "announce_on_speaker",
        (
            "Say a message OUT LOUD on a speaker in the house. Use whenever the "
            "request names a speaker or room to say something on: 'tell Carlos "
            "I'm trying to call him on the kitchen speaker', 'announce dinner is "
            "ready in the living room', 'say it out loud in the nursery', 'tell "
            "everyone to come downstairs'. "
            + (f"Known rooms: {_announce_rooms}. " if _announce_rooms else "")
            + "message MUST be the user's own words. Strip the addressing part "
            "('tell Carlos') and the location part ('on the kitchen speaker'); "
            "keep EVERYTHING else exactly as said. The ONLY change allowed is "
            "flipping pronouns so it reads as spoken TO the recipient ('call "
            "him' -> 'call you'). Do not summarise, soften, censor, re-word or "
            "add commentary. NEVER put the message in brackets of any kind, "
            "never write a placeholder, and never address the recipient by "
            "name — a 'Message from <sender>' prefix is added automatically. "
            "Never read the message back. "
            "EXAMPLES (input -> arguments): "
            "'tell Carlos I'm trying to call him on the kitchen speaker' -> "
            "room='kitchen', message=\"I'm trying to call you.\"  |  "
            "'announce in the living room that dinner is ready' -> "
            "room='living room', message='Dinner is ready.'  |  "
            "'tell everyone to come downstairs' -> room='everywhere', "
            "message='Come downstairs.'  |  "
            "'say on the office speaker that I'm running late' -> "
            "room='office', message=\"I'm running late.\" "
            "If NO speaker or room is named, use send_partner_message instead."
        ),
        {
            "room": {
                "type": "string",
                "description": (
                    "Where to say it, e.g. 'kitchen', 'living room', 'nursery'. "
                    "Use 'everywhere' for all speakers."
                ),
            },
            "message": {
                "type": "string",
                "description": "The exact words to say out loud, verbatim.",
            },
            "sender": {
                "type": "string",
                "description": (
                    "OMIT THIS. Only ever set it when the user says the "
                    "message is from a named THIRD person ('tell Carlos that "
                    "Maria called'), and then it is that person's name. Never "
                    "'user', 'me' or any placeholder — the sender is detected "
                    "automatically."
                ),
            },
        },
        ["room", "message"],
    ))

    # ===== MUSIC =====
    if config.enable_music and config.room_player_mapping:
        rooms_list = ", ".join(config.room_player_mapping.keys())
        tools.append(_tool(
            "control_music",
            (
                f"Room-based music. Rooms: {rooms_list}. "
                "ROUTING (follow exactly): "
                "(1) User says 'shuffle X' → action='shuffle', query=X. ALWAYS use shuffle when the user says 'shuffle'; this plays an official Apple Music playlist like 'X Essentials' in shuffle mode. Never substitute action='play' for a shuffle request. "
                "(2) 'play <artist-name>' with no specific song named → action='play', media_type='artist', artist=<artist-name>. This plays the artist's discography/radio; do NOT pick media_type='track' just because a song happens to share the artist's name. "
                "(3) 'play <song> by <artist>' → action='play', media_type='track', query=<song>, artist=<artist>. "
                "VERBATIM TITLES: copy the title EXACTLY as the user said it. Never "
                "'correct' its spelling, grammar or word forms — song titles are full of "
                "deliberate wordplay (Wale's 'Passive Aggres-Her', 'Narciss-Her'), and "
                "'fixing' it to 'Passive Aggressive Her' searches for a song that does not "
                "exist. The search layer already handles misheard and misspelled titles. "
                "(4) 'play <album> album' or '<album> album by <artist>' → action='play', media_type='album', album=<album>. "
                "(5) To play a result returned by search_music: action='play' (or 'shuffle' for a playlist), media_uri=<the candidate's media_uri>, media_type=<the candidate's media_type>, and set query=<the candidate's name> so it can be announced. When media_uri is set, no search runs — the exact item plays. "
                "ACTION SYNONYMS — when the user says any of these, ALWAYS call control_music with the mapped action (do NOT respond 'didn't catch that' for music intent; if the utterance is about audio playback at all, route it here): "
                "skip_previous ← 'previous track', 'previous song', 'go back', 'go back a song', 'skip back', 'bring it back', 'bring the track back', 'bring the song back', 'last song', 'back one'. "
                "skip_next ← 'next', 'next track', 'next song', 'skip', 'skip ahead', 'skip this', 'forward'. "
                "restart_track ← 'restart', 'restart the song', 'play it again', 'play that again', 'replay', 'replay this', 'from the top', 'start over', 'rewind'. "
                "pause ← 'pause', 'pause the music', 'hold on', 'hold the music'. "
                "resume ← 'resume', 'unpause', 'keep playing', 'continue the music', 'play it' (when something is paused). "
                "NEVER for a named TV/video device: 'pause/resume/stop/play the Shield', 'the TV', 'the Apple TV' → control_tv, not control_music. "
                "stop ← 'stop', 'stop the music', 'kill it', 'turn it off', 'shut the music off'. "
                "what_playing ← 'what's playing', 'what song is this', 'who is this', 'name this song'. "
                "transfer ← 'move it to X', 'play this in X instead', 'send it to X'. "
                "room is OPTIONAL — default is the speaker that heard the request; pass room ONLY when the user explicitly names a different one (e.g. 'in the master bathroom', 'on the kitchen speaker'). "
                "For specific devices use control_device. "
                "Curated kids playlists: pass the phrase as query — 'lullabies' (baby lullabies) and 'children's classical'/'Baby Einstein' (soothing classical for babies)."
            ),
            {
                "action": {"type": "string", "enum": ["play", "pause", "resume", "stop", "skip_next", "skip_previous", "restart_track", "what_playing", "transfer", "shuffle", "volume_up", "volume_down", "set_volume"]},
                "media_type": {"type": "string", "enum": ["artist", "album", "track"]},
                "query": {"type": "string", "description": "Track/artist/album name. For ordinal/themed (e.g. 'first christmas album') use the full phrase. When playing a search_music result, set this to the candidate's name for the announcement."},
                "album": {"type": "string"},
                "artist": {"type": "string"},
                "media_uri": {"type": "string", "description": "Exact media_uri from a search_music result. With action='play' or 'shuffle', plays it directly with no re-search."},
                "room": {"type": "string"},
                "volume": {"type": "integer", "description": "0-100"},
            },
            ["action"]
        ))

        tools.append(_tool(
            "search_music",
            (
                "Find the exact track, album, artist, or playlist to play BEFORE playing it. "
                "Use this whenever a request is vague, possibly misheard, or when an artist name "
                "could collide with a song title (e.g. 'Gucci Mane' is both an artist and a track). "
                "Queries are resolved through MusicBrainz, so loose, partial, or misspelled names "
                "still resolve to the real thing — which is exactly why you must pass the title "
                "VERBATIM as the user said it. Never 'correct' its spelling, grammar or word forms: "
                "titles use deliberate wordplay (Wale's 'Passive Aggres-Her'), and rewriting it to "
                "'Passive Aggressive Her' searches for a song that does not exist. "
                "If the result says the item is not in the catalog, say so — do NOT retry with "
                "another spelling, a shorter query, or a different media_type. "
                "Returns a ranked list of candidates, each with a "
                "'media_uri', 'media_type', name, and artist. "
                "Then play your pick: control_music(action='play', media_uri=<candidate media_uri>, "
                "media_type=<candidate media_type>, query=<candidate name>). "
                "For a playlist candidate, use action='shuffle' instead of 'play'. "
                "Note: MusicBrainz has no playlists — playlist candidates come straight from Apple Music."
            ),
            {
                "query": {"type": "string", "description": "Song, album, artist, or playlist name. Vague/partial/misspelled is fine."},
                "media_type": {"type": "string", "enum": ["track", "album", "artist", "playlist"], "description": "What kind of item to find."},
                "artist": {"type": "string", "description": "Artist name when known, to narrow results."},
            },
            ["query"]
        ))

    # ===== TIMERS (always enabled) =====
    tools.append(_tool(
        "control_timer", "Control timers.",
        {
            "action": {"type": "string", "enum": ["start", "cancel", "pause", "resume", "status", "add", "restart", "finish"]},
            "duration": {"type": "string", "description": "e.g. '10 minutes', 'half an hour'"},
            "name": {"type": "string"},
            "add_time": {"type": "string"}
        },
        ["action"]
    ))

    # ===== LISTS (always enabled) =====
    tools.append(_tool(
        "manage_list",
        "Manage the household lists (Shopping, Costco, Amazon, ...). clear/show/sort REQUIRE status param.",
        {
            "action": {"type": "string", "enum": ["add", "complete", "remove", "remove_all", "show", "clear", "sort", "list_all"]},
            "item": {"type": "string", "description": "The item alone, WITHOUT the list name ('hdmi cable', not 'hdmi cable to amazon')."},
            "list_name": {"type": "string", "description": "Which list: 'shopping', 'costco', 'amazon', etc. Extract from phrases like 'to the costco list' or 'to amazon'. Omit only when no list is named (defaults to the shopping list)."},
            "status": {"type": "string", "enum": ["active", "completed"], "description": "Required for clear/show/sort"}
        },
        ["action"]
    ))

    # ===== DEVICE CONTROL (always enabled) =====
    tools.append(_tool(
        "control_device",
        "Control lights, switches, locks, fans, covers, media_player, scripts, automations. For 'launch X' pass device=X as-is (app/script name). Only include params the user requested.",
        {
            "device": {"type": "string", "description": "Fuzzy-matched name."},
            "entity_id": {"type": "string"},
            "entity_ids": {"type": "array", "items": {"type": "string"}},
            "area": {"type": "string"},
            "domain": {"type": "string", "enum": ["light", "switch", "lock", "cover", "fan", "media_player", "climate", "vacuum", "scene", "script", "automation", "all"]},
            "action": {"type": "string", "enum": ["turn_on", "turn_off", "toggle", "dim", "lock", "unlock", "open", "close", "stop", "preset", "set_position", "play", "pause", "resume", "next", "previous", "volume_up", "volume_down", "set_volume", "mute", "unmute", "set_temperature", "set_hvac_mode", "start", "dock", "locate", "return_home", "activate", "launch"], "description": "For light brightness use turn_on with brightness. set_position/position are for covers only."},
            "brightness": {"type": "integer", "description": "Light brightness percent 0-100 (NOT 0-255)."},
            "color": {"type": "string"},
            "color_temp": {"type": "integer"},
            "position": {"type": "integer"},
            "volume": {"type": "integer"},
            "temperature": {"type": "number"},
            "hvac_mode": {"type": "string", "enum": ["heat", "cool", "heat_cool", "auto", "off"]},
            "fan_speed": {"type": "string", "enum": ["low", "medium", "high", "auto"]}
        },
        ["action", "device"]
    ))

    # Dedicated TV/video transport tool — small and single-purpose so the brain
    # stops sending "pause/resume the Shield" to control_music (2026-09-09: the
    # prompt rule AND the control_music description both said "named device →
    # control_device" and gemma still picked control_music, which only knows
    # Music Assistant players and answered "already paused" with a Netflix
    # stream running). Executes through control_device with domain pinned to
    # media_player; no fallback, no re-routing.
    tools.append(_tool(
        "control_tv",
        "Playback control of a NAMED TV / video device: 'pause the Shield', "
        "'resume the Shield', 'play the TV', 'stop the Apple TV', 'next episode on "
        "the Shield', 'mute the TV'. Use whenever pause/resume/play/stop/next/"
        "previous/mute names a TV-like device (Shield, TV, Apple TV, Roku) — that "
        "is video on the screen, NOT music. Do NOT use for music, 'pause the "
        "music', or a bare 'pause' (those are control_music).",
        {
            "action": {"type": "string", "enum": ["pause", "resume", "play", "stop", "next", "previous", "mute", "unmute", "volume_up", "volume_down", "turn_on", "turn_off"]},
            "device": {"type": "string", "description": "The TV device as the user named it, e.g. 'Shield', 'TV', 'Apple TV'."},
        },
        ["action", "device"],
    ))

    # Dedicated speaker/voice volume tool — small and single-purpose so weak
    # local models reliably call it instead of missing the volume action inside
    # control_device's large enum. Targets the satellite that heard the request.
    tools.append(_tool(
        "set_speaker_volume",
        "Set, raise, or lower the volume of THIS speaker — the voice satellite the user is "
        "talking to. Use for 'set your volume to N', 'set the speaker volume to N', "
        "'turn your volume up/down', 'louder', 'quieter'. Do NOT use for music volume "
        "(use control_music) or for other named devices/TVs (use control_device).",
        {
            "action": {"type": "string", "enum": ["set", "up", "down"]},
            "level": {"type": "integer", "description": "Target volume 0-100; required when action=set."},
        },
        ["action"],
    ))

    # Dedicated fan speed/preset tool — small and single-purpose so weak local
    # models reliably set fan speed instead of missing it inside control_device's
    # large action enum (which can't express a numeric percentage or preset mode
    # at all). Use control_device only to turn a fan fully on/off.
    tools.append(_tool(
        "set_fan_speed",
        "Set a FAN's speed or preset mode. Use for 'set the fan to 20 percent', "
        "'set the ceiling fan to high/low', 'turn the fan up/down', 'set the fan to "
        "fresh/nature mode'. Pass the fan's name in `device` (e.g. 'ceiling fan'); "
        "omit only if there's a single fan. For exact numbers use `percentage`; for "
        "low/medium/high use `level`; for a named mode use `preset_mode`. Use "
        "control_device (turn_on/turn_off) only to switch a fan fully on or off.",
        {
            "device": {"type": "string", "description": "Fuzzy-matched fan name, e.g. 'ceiling fan'."},
            "entity_id": {"type": "string"},
            "action": {"type": "string", "enum": ["set", "up", "down"], "description": "up/down steps the speed; omit for set."},
            "percentage": {"type": "integer", "description": "Exact speed 0-100 when the user gives a number."},
            "level": {"type": "string", "enum": ["low", "medium", "high", "auto"], "description": "Named speed."},
            "preset_mode": {"type": "string", "description": "Named preset mode the fan supports, e.g. 'fresh' or 'nature'."},
        },
        [],
    ))

    # Dedicated white-noise-machine sound tool — small and single-purpose so
    # weak local models reliably pick sounds instead of failing through
    # control_device (which can't express a tone at all). Plain on/off of the
    # machine stays with control_device.
    tools.append(_tool(
        "set_white_noise_sound",
        "Play a specific SOUND on the baby's white noise machine (sound machine), and/or set "
        "its volume. Use for 'play rain on the white noise machine', 'change the white noise "
        "to ocean waves', 'put on the shushing sound', 'set the white noise volume to 40'. "
        "Call with no arguments to LIST the sounds it can play. Do NOT use for music or "
        "speakers (use control_music), and use control_device just to turn the machine on/off.",
        {
            "sound": {"type": "string", "description": "Sound name, e.g. 'rain', 'ocean waves', 'shushing', 'lullaby'."},
            "volume": {"type": "integer", "description": "Volume 0-100 (starts playback if the machine is off)."},
        },
        [],
    ))

    # ===== SOFABATON ACTIVITIES =====
    if config.sofabaton_activities:
        activity_names = [a.get("name", "") for a in config.sofabaton_activities if a.get("name")]
        tools.append(_tool(
            "control_sofabaton",
            f"SofaBaton multi-device activities. Activities: {', '.join(activity_names)}. Use control_device for individual devices.",
            {"activity": {"type": "string"}, "action": {"type": "string", "enum": ["start", "stop"]}},
            ["activity", "action"]
        ))

    # ===== WEB SEARCH =====
    if config.enable_search and config.tavily_api_key:
        tools.append(_tool(
            "web_search", "General web search to ANSWER factual questions — current events, news, reviews, prices, and how/when/should/can questions, advice, and recommendations. Prefer this for any question Wikipedia cannot directly answer (anything beyond background on a single named entity). NOT for a team's scores, live games, schedule, standings or odds — use get_sports_info.",
            {
                "query": {"type": "string"},
                "days": {"type": "integer", "description": "Limit to last N days"},
                "include_domains": {"type": "array", "items": {"type": "string"}},
                "exclude_domains": {"type": "array", "items": {"type": "string"}}
            },
            ["query"]
        ))

    return tools


class ToolConfig:
    """Configuration for tool building.

    This class wraps the entity configuration to provide a clean interface
    for the build_tools function.
    """

    def __init__(self, entity):
        """Initialize from entity configuration."""
        self.enable_weather = entity.enable_weather
        self.enable_calendar = entity.enable_calendar
        self.enable_cameras = entity.enable_cameras
        self.enable_sports = entity.enable_sports
        self.enable_places = entity.enable_places
        self.enable_thermostat = entity.enable_thermostat
        self.enable_device_status = entity.enable_device_status
        self.enable_wikipedia = entity.enable_wikipedia
        self.enable_music = entity.enable_music
        self.enable_search = entity.enable_search
        self.enable_plants = entity.enable_plants

        self.openweathermap_api_key = entity.openweathermap_api_key
        self.google_places_api_key = entity.google_places_api_key
        self.tavily_api_key = entity.tavily_api_key

        self.thermostat_entity = entity.thermostat_entity
        self.thermostat_temp_step = entity.thermostat_temp_step
        self.temp_unit = entity.temp_unit

        self.calendar_entities = entity.calendar_entities
        self.room_player_mapping = entity.room_player_mapping
        self.sofabaton_activities = getattr(entity, 'sofabaton_activities', [])
        self.frigate_camera_names = getattr(entity, 'frigate_camera_names', {})
