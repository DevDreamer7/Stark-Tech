"""Tests for the Gemini chat context builder."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import chat, speak  # noqa: E402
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
        self.assertTrue(speak.voice_for("hi").startswith("hi-IN"))
        self.assertTrue(speak.voice_for("mai").startswith("hi-IN"))
        self.assertTrue(speak.voice_for("ur").startswith("ur-PK"))

    def test_detect_language_from_script(self):
        self.assertEqual(speak.detect_language("नेपाली पाठ"), "ne")
        self.assertEqual(speak.detect_language("اردو"), "ur")
        self.assertEqual(speak.detect_language("Hello there"), "en")
        self.assertEqual(speak.detect_language("Hello there", "hi"), "hi")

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
