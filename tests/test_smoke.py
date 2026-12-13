"""Tests for the smoke-drift engine and the SMS generator."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import alerts, smoke  # noqa: E402

EAST_CITY = [{"name": "EastTown", "lat": 26.4525, "lon": 87.2718}]
WEST_CITY = [{"name": "WestTown", "lat": 27.0104, "lon": 84.8770}]


def cell(lat, lon, wind_dir, wind_speed=12.0, band="high", district="Test"):
    return {
        "cell_id": "%.1f_%.1f" % (lat, lon),
        "lat": lat,
        "lon": lon,
        "district": district,
        "risk_score": 0.82,
        "risk_band": band,
        "wind_speed": wind_speed,
        "wind_dir": wind_dir,
    }


class TestWindConvention(unittest.TestCase):
    def test_west_wind_drifts_east(self):
        self.assertEqual(smoke.drift_bearing(270.0), 90.0)

    def test_south_west_wind_drifts_north_east(self):
        self.assertEqual(smoke.drift_bearing(225.0), 45.0)

    def test_wrap_around(self):
        self.assertEqual(smoke.drift_bearing(0.0), 180.0)
        self.assertEqual(smoke.drift_bearing(190.0), 10.0)

    def test_west_wind_flags_city_to_east(self):
        plumes = smoke.compute_plumes([cell(27.0, 85.0, 270.0)], cities=EAST_CITY)
        self.assertEqual(len(plumes), 1)
        self.assertEqual(plumes[0]["target_city"], "EastTown")
        self.assertEqual(plumes[0]["drift_dir"], 90.0)

    def test_west_wind_does_not_flag_city_to_west(self):
        plumes = smoke.compute_plumes([cell(27.0, 85.0, 270.0)], cities=WEST_CITY)
        self.assertEqual(plumes, [])

    def test_drift_is_opposite_for_reversed_wind(self):
        east_plumes = smoke.compute_plumes([cell(27.0, 85.0, 270.0)], cities=WEST_CITY)
        west_plumes = smoke.compute_plumes([cell(27.0, 85.0, 90.0)], cities=WEST_CITY)
        self.assertEqual(east_plumes, [])
        self.assertEqual(len(west_plumes), 1)

    def test_eta_uses_distance_over_speed(self):
        plumes = smoke.compute_plumes([cell(27.0, 85.0, 270.0, wind_speed=10.0)], cities=EAST_CITY)
        self.assertAlmostEqual(plumes[0]["eta_hours"], round(plumes[0]["distance_km"] / 10.0, 1), places=1)

    def test_range_limit(self):
        far_city = [{"name": "Far", "lat": 27.0, "lon": 70.0}]
        self.assertEqual(smoke.compute_plumes([cell(27.0, 85.0, 270.0)], cities=far_city), [])

    def test_only_high_risk_cells_flagged(self):
        self.assertEqual(smoke.compute_plumes([cell(27.0, 85.0, 270.0, band="medium")], cities=EAST_CITY), [])

    def test_slow_wind_does_not_divide_by_zero(self):
        plumes = smoke.compute_plumes([cell(27.0, 85.0, 270.0, wind_speed=0.0)], cities=EAST_CITY)
        self.assertEqual(len(plumes), 1)
        self.assertGreater(plumes[0]["eta_hours"], 0)


class TestGeography(unittest.TestCase):
    def test_haversine_known_distance(self):
        # Kathmandu to Birgunj is about 90 km in a straight line.
        distance = smoke.haversine_km(27.7172, 85.3240, 27.0104, 84.8770)
        self.assertGreater(distance, 85)
        self.assertLess(distance, 95)

    def test_bearing_due_east(self):
        self.assertAlmostEqual(smoke.initial_bearing(27.0, 85.0, 27.0, 86.0), 90.0, delta=1.0)

    def test_angular_difference_wraps(self):
        self.assertAlmostEqual(smoke.angular_difference(350.0, 10.0), 20.0)
        self.assertAlmostEqual(smoke.angular_difference(10.0, 350.0), 20.0)
        self.assertAlmostEqual(smoke.angular_difference(90.0, 270.0), 180.0)


class TestAlerts(unittest.TestCase):
    def make_day(self, bands):
        cells = [cell(27.0, 85.0, 270.0, district=d, band=b) for d, b in bands]
        return {"day_offset": 0, "date": "2026-03-20", "cells": cells}

    def test_alert_with_high_risk_and_smoke(self):
        day = self.make_day([("Bara", "high"), ("Makwanpur", "high")])
        plumes = smoke.compute_plumes(day["cells"], cities=EAST_CITY)
        result = alerts.compose_alert(day, plumes)
        self.assertTrue(result["has_high_risk"])
        self.assertTrue(result["has_smoke"])
        self.assertIn("उच्च जोखिम", result["sms"])
        self.assertLessEqual(result["char_count"], 200)
        self.assertEqual(result["char_count"], len(result["sms"]))
        self.assertIn("High risk", result["sms_en"])

    def test_alert_without_smoke(self):
        day = self.make_day([("Chitwan", "high")])
        result = alerts.compose_alert(day, [])
        self.assertTrue(result["has_high_risk"])
        self.assertFalse(result["has_smoke"])
        self.assertIn("उच्च जोखिम", result["sms"])

    def test_alert_with_no_high_risk(self):
        day = self.make_day([("Chitwan", "low"), ("Bara", "medium")])
        result = alerts.compose_alert(day, [])
        self.assertFalse(result["has_high_risk"])
        self.assertFalse(result["has_smoke"])
        self.assertTrue(result["sms"])
        self.assertLessEqual(result["char_count"], 200)

    def test_district_list_is_capped(self):
        bands = [("D%d" % i, "high") for i in range(8)]
        result = alerts.compose_alert(self.make_day(bands), [])
        self.assertLessEqual(result["char_count"], 200)


if __name__ == "__main__":
    unittest.main()
