"""Standalone unit tests for the play/shuffle music-start rule in tools/intent_router.py.

Run: python -m unittest tests.test_music_start_gate
Loads the module by path so no Home Assistant install is needed.
"""
import copy
import importlib.util
import pathlib
import unittest

_p = pathlib.Path(__file__).resolve().parents[1] / "custom_components/purellm/tools/intent_router.py"
_spec = importlib.util.spec_from_file_location("purellm_intent_router", _p)
router = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(router)


def _tool(name, properties=None, description=""):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": [],
            },
        },
    }


CONTROL_MUSIC = _tool(
    "control_music",
    {
        "action": {"type": "string", "enum": [
            "play", "pause", "resume", "stop", "skip_next", "skip_previous",
            "restart_track", "what_playing", "transfer", "shuffle",
            "volume_up", "volume_down", "set_volume"]},
        "media_type": {"type": "string"},
        "query": {"type": "string"},
        "album": {"type": "string"},
        "artist": {"type": "string"},
        "media_uri": {"type": "string"},
        "room": {"type": "string"},
        "volume": {"type": "integer"},
    },
    "Room-based music. Rooms: kitchen, office. ROUTING (follow exactly): ...",
)
ALL_TOOLS = [
    CONTROL_MUSIC,
    _tool("search_music"),
    _tool("control_device"),
    _tool("check_device_status"),
    _tool("control_tv"),
    _tool("set_speaker_volume"),
    _tool("set_fan_speed"),
    _tool("set_white_noise_sound"),
    _tool("get_current_datetime"),
    _tool("web_search"),
    _tool("report_garbled_speech"),
    _tool("manage_list"),
]


def offered(text, context=None):
    tools = router.filter_tools_by_intent(
        copy.deepcopy(ALL_TOOLS), router.classify_intent(text), text, context_text=context,
    )
    return {t["function"]["name"]: t["function"] for t in tools}


def can_start_music(text, context=None):
    tools = offered(text, context)
    if "search_music" in tools:
        return True
    music = tools.get("control_music")
    if not music:
        return False
    props = music["parameters"]["properties"]
    return "play" in props["action"]["enum"] or "query" in props


class StartWordTests(unittest.TestCase):
    def test_start_words(self):
        for text in ("Play jazz", "play the beatles in the kitchen", "Shuffle Drake.",
                     "can you play something", "Play it again", "pon música", "reproduce salsa"):
            self.assertTrue(router.music_start_requested(text), text)

    def test_not_start_words(self):
        for text in ("Turn on the Christmas tree music.", "stop the music", "what's playing",
                     "replay", "display the weather", "turn on my christmas playlist",
                     "next song", "", None):
            self.assertFalse(router.music_start_requested(text), text)


class ToolShapeTests(unittest.TestCase):
    def test_device_named_music_cannot_start_music(self):
        tools = offered("Turn on the Christmas tree music.")
        self.assertIn("control_device", tools)
        self.assertNotIn("search_music", tools)
        self.assertFalse(can_start_music("Turn on the Christmas tree music."))

    def test_transport_shape(self):
        props = offered("stop the music")["control_music"]["parameters"]["properties"]
        self.assertEqual(
            props["action"]["enum"],
            ["pause", "resume", "stop", "skip_next", "skip_previous", "restart_track",
             "what_playing", "transfer", "volume_up", "volume_down", "set_volume"],
        )
        self.assertEqual(sorted(props), ["action", "room", "volume"])

    def test_transport_description_keeps_rooms(self):
        desc = offered("pause")["control_music"]["description"]
        self.assertIn("Rooms: kitchen, office.", desc)
        self.assertIn("CANNOT start", desc)

    def test_play_and_shuffle_keep_full_tools(self):
        for text in ("Play Christmas tree music in the kitchen", "Shuffle Christmas music"):
            tools = offered(text)
            self.assertIn("search_music", tools, text)
            self.assertEqual(tools["control_music"], CONTROL_MUSIC["function"], text)

    def test_no_start_word_never_starts_music(self):
        for text in ("turn on some christmas music", "put on some jazz", "i want to hear music",
                     "next track.", "skip this song", "what song is this", "hello there"):
            self.assertFalse(can_start_music(text), text)

    def test_followup_reply_inherits_start_word(self):
        self.assertTrue(can_start_music("the kitchen music", context="Play some jazz"))
        self.assertFalse(can_start_music("the kitchen music", context="Turn on the music box"))

    def test_source_tools_not_mutated(self):
        before = copy.deepcopy(CONTROL_MUSIC)
        tools = [CONTROL_MUSIC, _tool("search_music"), _tool("control_device")]
        router.filter_tools_by_intent(tools, {"music", "device"}, "turn on the tree music")
        self.assertEqual(CONTROL_MUSIC, before)

    def test_start_call_detection(self):
        self.assertTrue(router.is_music_start_call("search_music", {"query": "x"}))
        self.assertTrue(router.is_music_start_call("control_music", {"action": "play"}))
        self.assertTrue(router.is_music_start_call("control_music", {"action": "Shuffle"}))
        for action in ("stop", "pause", "resume", "skip_next", "what_playing", "volume_down"):
            self.assertFalse(router.is_music_start_call("control_music", {"action": action}), action)
        self.assertFalse(router.is_music_start_call("control_music", None))
        self.assertFalse(router.is_music_start_call("control_device", {"action": "play"}))

    def test_rule_note_names_both_start_words(self):
        self.assertIn("'play'", router.MUSIC_START_RULE_NOTE)
        self.assertIn("'shuffle'", router.MUSIC_START_RULE_NOTE)
        self.assertNotIn("\x08", router.MUSIC_START_RULE_NOTE)

    def test_no_user_text_is_untouched(self):
        tools = router.filter_tools_by_intent(copy.deepcopy(ALL_TOOLS), {"music"})
        names = {t["function"]["name"] for t in tools}
        self.assertIn("search_music", names)


if __name__ == "__main__":
    unittest.main()
