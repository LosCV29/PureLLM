"""Standalone unit tests for tools/weather.py forecast_type resolution.

Run: python -m unittest tests.test_weather_forecast_type
Loads the module by path with its package imports stubbed, so no Home
Assistant install is needed.
"""
import importlib.util, pathlib, sys, types, unittest

_root = pathlib.Path(__file__).resolve().parents[1] / "custom_components/purellm"


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


for _pkg in ("purellm_wx", "purellm_wx.tools", "purellm_wx.utils"):
    _stub(_pkg).__path__ = []
_stub("purellm_wx.const", API_TIMEOUT=15)
_stub("purellm_wx.utils.helpers", format_time_remaining=lambda *a, **k: "", str_arg=lambda a, k, d="": a.get(k, d))
_stub("purellm_wx.utils.http_client", fetch_json=None, log_and_error=None)
try:
    import aiohttp  # noqa: F401
except ImportError:  # the resolver itself never touches aiohttp
    _stub("aiohttp")

_spec = importlib.util.spec_from_file_location("purellm_wx.tools.weather", _root / "tools/weather.py")
weather = importlib.util.module_from_spec(_spec)
sys.modules["purellm_wx.tools.weather"] = weather
_spec.loader.exec_module(weather)
resolve = weather._resolve_forecast_type


class ForecastTypeTests(unittest.TestCase):
    def test_plain_weather_question_is_always_current(self):
        # 2026-12-05: the brain picked `today` for these and the speaker read
        # the rain sentence instead of the configured "It's currently…" answer.
        for q in ("What's the weather?", "what is the weather", "What's the weather today",
                  "How's the weather outside?", "What's the temperature?", "¿Cómo está el clima?"):
            for picked in ("today", "current", "day", "daily", None, ""):
                self.assertEqual(resolve(picked, q), "current", (q, picked))

    def test_rain_questions_keep_the_rain_answer(self):
        for q in ("Will it rain today?", "Do I need an umbrella?", "Any storms today?",
                  "Is it going to pour later", "¿Va a llover hoy?"):
            self.assertEqual(resolve("today", q), "today", q)
            self.assertEqual(resolve("rain", q), "today", q)

    def test_other_forecast_types_are_untouched(self):
        q = "What's the weather?"
        for picked, want in (("tomorrow", "tomorrow"), ("weekly", "weekly"), ("hourly", "hourly"),
                             ("sun_times", "sun_times"), ("alerts", "alerts"), ("tonight", "hourly")):
            self.assertEqual(resolve(picked, q), want, picked)

    def test_no_user_query_leaves_the_pick_alone(self):
        self.assertEqual(resolve("today", ""), "today")


if __name__ == "__main__":
    unittest.main()
