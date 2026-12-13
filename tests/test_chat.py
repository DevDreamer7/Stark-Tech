"""Tests for the Gemini chat context builder."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import chat, grid, smoke, speak  # noqa: E402
from pathlib import Path
import tempfile


DAY = {
    "day_offset": 0,
    "date": "2025-05-29",
    "cells": [
        {
            "cell_id": "27.5_84.5",
            "lat": 27.5,
            "lon": 84.5,
            "district": "Chitwan",
            "risk_score": 0.88,
            "risk_band": "high",
            "wind_speed": 12.0,
            "wind_dir": 270.0,
            "features": {"tmax": 34, "rh_min": 22, "rain_30d": 3.0, "days_since_rain": 21},
            "top_reasons": ["days_since_rain: 21 days", "rh_min: 22%"],
        },
        {
            "cell_id": "28.0_85.0",
            "lat": 28.0,
            "lon": 85.0,
            "district": "Kathmandu",
            "risk_score": 0.2,
            "risk_band": "low",
            "wind_speed": 5.0,
            "wind_dir": 90.0,
            "features": {},
            "top_reasons": [],
        },
    ],
}

PLUMES = [
    {"district": "Chitwan", "target_city": "Kathmandu", "distance_km": 88.2, "drift_dir": 90.0, "eta_hours": 7}
]
ALERT = {"sms": "उच्च जोखिम", "sms_en": "High risk", "char_count": 10}
METRICS = {
    "model_name": "RandomForestClassifier",
    "train_seasons": ["2023", "2024"],
    "test_season": "2025",
    "model_metrics": {"roc_auc": 0.81, "top_10_pct_hit_rate": 0.017, "precision": 0.02, "recall": 0.48},
    "baseline_metrics": {"roc_auc": 0.53, "top_10_pct_hit_rate": 0.004, "precision": 0.01, "recall": 0.3},
}


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.text = chat.build_context(DAY, PLUMES, ALERT, METRICS, [{"lat": 27.0, "lon": 85.0}])

    def test_includes_high_risk_district(self):
        self.assertIn("Chitwan 0.88", self.text)

    def test_includes_plume_route_and_eta(self):
        self.assertIn("from Chitwan toward Kathmandu", self.text)
        self.assertIn("ETA 7 h", self.text)

    def test_includes_sms_and_metrics(self):
        self.assertIn("NEPALI SMS", self.text)
        self.assertIn("ROC-AUC 0.81", self.text)

    def test_keeps_limits(self):
        self.assertIn("ignition is not modelled", self.text)
        self.assertIn("1 detections", self.text)

    def test_selected_square_reasons(self):
        text = chat.build_context(DAY, PLUMES, ALERT, METRICS, [], selected=DAY["cells"][0])
        self.assertIn("SELECTED SQUARE: Chitwan", text)
        self.assertIn("days_since_rain: 21 days", text)


class ConfigTest(unittest.TestCase):
    def test_missing_key_raises(self):
        old = os.environ.pop("GEMINI_API_KEY", None)
        old_google = os.environ.pop("GOOGLE_API_KEY", None)
        try:
            if chat.api_key():
                self.skipTest("a real key is set on this machine")
            self.assertFalse(chat.is_configured())
            with self.assertRaises(chat.ChatConfigError):
                chat.ask("hello", "DATA")
        finally:
            if old:
                os.environ["GEMINI_API_KEY"] = old
            if old_google:
                os.environ["GOOGLE_API_KEY"] = old_google


if __name__ == "__main__":
    unittest.main()


class SaveKeyTest(unittest.TestCase):
    """The key box writes the key to .env and keeps the other lines."""

    def test_save_key_writes_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("GEMINI_MODEL=gemini-3.8-flash\nGEMINI_API_KEY=old-key\n", encoding="utf-8")

            chat.save_api_key("AIzaNewKey1234567890", path)

            text = path.read_text(encoding="utf-8")
            self.assertIn("GEMINI_API_KEY=AIzaNewKey1234567890", text)
            self.assertIn("GEMINI_MODEL=gemini-3.8-flash", text)
            self.assertEqual(text.count("GEMINI_API_KEY"), 1)

    def test_save_key_creates_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"

            chat.save_api_key("  AIzaFresh  ", path)

            self.assertEqual(path.read_text(encoding="utf-8"), "GEMINI_API_KEY=AIzaFresh\n")



class DistrictContextTest(unittest.TestCase):
    def setUp(self):
        self.text = chat.build_context(DAY, PLUMES, ALERT, METRICS, [{"lat": 27.0, "lon": 85.0}])

    def test_low_district_is_in_the_block(self):
        self.assertIn("Kathmandu 0.20 low", self.text)
        self.assertIn("fires today 0", self.text)

    def test_fire_is_assigned_to_nearest_district(self):
        self.assertIn("Chitwan 0.88 high", self.text)
        self.assertIn("fires today 1", self.text)

    def test_smoke_notes_both_ways(self):
        self.assertIn("smoke plume from here toward Kathmandu", self.text)
        self.assertIn("smoke coming from Chitwan", self.text)

    def test_districts_with_no_grid_square_are_named(self):
        self.assertIn("NOT IN GRID", self.text)
        self.assertIn("Jhapa", self.text)

    def test_model_must_not_say_data_does_not_match(self):
        self.assertIn("Never say", chat.SYSTEM_INSTRUCTION)
        self.assertIn("data does not match", chat.SYSTEM_INSTRUCTION)


class SpeechTest(unittest.TestCase):
    def test_voice_for_each_language(self):
        self.assertTrue(speak.voice_for("ne").startswith("ne-NP"))
        self.assertTrue(speak.voice_for("en").startswith("en-US"))
        self.assertTrue(speak.voice_for("mai").startswith("ne-NP"))
        self.assertTrue(speak.voice_for("hi").startswith("en-US"))  # Hindi removed: falls back to English
        self.assertTrue(speak.voice_for("ur").startswith("en-US"))  # Urdu removed: falls back to English

    def test_detect_language_from_script(self):
        self.assertEqual(speak.detect_language("नेपाली पाठ"), "ne")
        self.assertEqual(speak.detect_language("اردو"), "en")  # Urdu removed
        self.assertEqual(speak.detect_language("Hello there"), "en")
        self.assertEqual(speak.detect_language("Hello there", "hi"), "en")  # Hindi removed

    def test_clean_text_removes_markdown(self):
        self.assertEqual(speak.clean_text("**High** risk #alert\n- 0.89"), "High risk alert 0.89")

    def test_speech_endpoint_returns_audio(self):
        import app as app_module

        class FakeSpeak:
            @staticmethod
            def synthesize(text, language=None):
                return b"fake-mp3"

        old = app_module.speak
        app_module.speak = FakeSpeak
        try:
            client = app_module.app.test_client()
            resp = client.post("/api/speech", json={"text": "Hello", "language": "en"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.data, b"fake-mp3")
            self.assertEqual(resp.mimetype, "audio/mpeg")
            self.assertEqual(client.post("/api/speech", json={"text": ""}).status_code, 400)
        finally:
            app_module.speak = old


class MapGridTest(unittest.TestCase):
    def test_map_cells_fill_rectangle_and_clip_to_border(self):
        cells = grid.build_map_cells(DAY["cells"])
        inside = [c for c in cells if not c.get("outside")]
        self.assertEqual(len(inside), 4)  # 2 lat x 2 lon rectangle, all clipped
        self.assertTrue(all(c.get("area") for c in inside))  # clipped, no gaps
        self.assertTrue(all(c.get("inside") is not None for c in inside))

    def test_outside_ring_is_threat_only(self):
        cells = grid.build_map_cells(DAY["cells"])
        ring = [c for c in cells if c.get("outside")]
        threats = grid.outside_plumes(DAY["cells"])
        keep = {(c["lat"], c["lon"]) for c in ring}
        spots = {(p["lat"], p["lon"]) for p in threats}
        # every ring square that stays is an earliest-warning spot
        self.assertTrue(keep <= spots)
        # at most one square per country and city survives
        seen = {(p["country"], p["target_city"]) for p in threats if (p["lat"], p["lon"]) in keep}
        self.assertEqual(len(seen), len(keep))
        for c in ring:
            self.assertIn(c.get("country"), ("India", "China (Tibet)"))
            self.assertEqual(c.get("area"), [])

    def test_outside_plume_uses_same_smoke_rule(self):
        day = {"cells": DAY["cells"]}
        city = {"name": "Kathmandu", "lat": 27.7172, "lon": 85.324}
        plumes = grid.outside_plumes(day["cells"], cities=[city])
        for p in plumes:
            self.assertEqual(p["source"], "outside")
            self.assertIn(p["country"], ("India", "China (Tibet)"))
            self.assertLess(p["angular_difference"], smoke.CONE_HALF_DEG)
            self.assertLess(p["distance_km"], smoke.MAX_RANGE_KM)

    def test_border_is_lat_lon_pairs(self):
        border = grid.nepal_border()
        self.assertGreater(len(border), 10)
        self.assertTrue(all(len(p) == 2 for p in border))


class LocateTest(unittest.TestCase):
    def test_private_ip_is_not_public(self):
        from src import locate
        self.assertFalse(locate.is_public_ip("127.0.0.1"))
        self.assertFalse(locate.is_public_ip("192.168.1.5"))
        self.assertFalse(locate.is_public_ip(""))
        self.assertTrue(locate.is_public_ip("8.8.8.8"))

    def test_detailed_border_has_all_points(self):
        border = grid.nepal_border()
        self.assertEqual(len(border), 202)
        lats = [p[0] for p in border]; lons = [p[1] for p in border]
        self.assertTrue(26.3 < min(lats) < 26.5 and 30.3 < max(lats) < 30.5)
        self.assertTrue(80.0 < min(lons) < 80.2 and 88.1 < max(lons) < 88.3)

    def test_nearby_report_finds_fire_and_smoke(self):
        from src import locate
        cells = [
            {"cell_id": "27.5_85.0", "lat": 27.5, "lon": 85.0, "district": "Makwanpur",
             "risk_band": "high", "risk_score": 0.9, "wind_speed": 15.0, "wind_dir": 270.0},
        ]
        fires = [{"lat": 27.72, "lon": 85.32}]
        import datetime as _dt
        # Point exactly on a LIVE satellite fire, inside the high cell.
        r = locate.nearby_report(27.72, 85.32, cells, fires, [],
                                 fires_source="NASA FIRMS VIIRS (live)",
                                 fires_date=_dt.date.today().isoformat())
        self.assertTrue(r["beep"])
        # Demo / cached points must never beep, even on top of the point.
        r2 = locate.nearby_report(27.72, 85.32, cells, fires, [],
                                  fires_source="NASA FIRMS VIIRS (cached fallback)",
                                  fires_date=_dt.date.today().isoformat())
        self.assertFalse(r2["beep"])
        self.assertFalse(r2["fires_real"])
        self.assertNotEqual(r2["level"], "fire-near")
        # Predicted smoke alone (no real fire) must not beep either.
        plumes = [{"lat": 27.5, "lon": 85.0, "district": "Makwanpur", "cell_id": "27.5_85.0",
                   "wind_dir": 270.0, "wind_speed": 15.0}]
        r3 = locate.nearby_report(27.72, 85.32, cells, [], plumes,
                                  fires_source=None, fires_date=None)
        self.assertFalse(r3["beep"])
        self.assertEqual(r["level"], "fire-near")
        self.assertTrue(r["alert"])
        self.assertTrue(r["stay_inside"])
        self.assertGreaterEqual(r["fires_near_30km"], 1)

    def test_nearby_endpoints(self):
        import app as app_module
        client = app_module.app.test_client()
        ok = client.post("/api/nearby", json={"lat": 27.72, "lon": 85.32})
        self.assertEqual(ok.status_code, 200)
        self.assertIn(ok.get_json()["level"], ("fire-near", "smoke-coming", "high-risk", "careful", "safe"))
        self.assertEqual(client.post("/api/nearby", json={}).status_code, 400)
        local = client.get("/api/mylocation").get_json()
        self.assertEqual(local["ok"], False)  # test client has no public IP
