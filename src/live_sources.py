"""Which real sources the app uses, and which it honestly cannot.

Kept as plain data so the page can show the truth in simple words:
what is live now, what needs a key, and what is not wired in.
"""

# (name, what it gives, status)
# status: "live" | "key" (needs a free key from the user) | "off" (not wired)
SOURCES = [
    ("Open-Meteo weather forecast", "Rain, wind, heat, humidity, pressure, cloud, UV and visibility for the next 3 days", "live"),
    ("Open-Meteo air quality", "Air pollution numbers (dust particles, AQI) for your place", "live"),
    ("OpenStreetMap map + Leaflet", "Street map, roads and place names under the colours", "live"),
    ("Nominatim place search", "Turns GPS points into place names, and finds a place by name", "live"),
    ("Open-Elevation", "Height above sea level for any point", "live"),
    ("DHM Nepal + BIPAD government alerts", "Official Nepal flood warnings, river levels and disaster alerts", "live"),
    ("NASA FIRMS satellite fires", "Real fire hotspots seen from space today", "key"),
    ("NASA POWER history", "Past weather facts for any point and date range", "live"),
    ("NASA GIBS satellite picture", "Real satellite photo of Nepal (Sentinel is ESA's name for such photos; this app uses NASA's free picture service)", "live"),
    ("Copernicus Sentinel (ESA)", "European satellite photos. Needs a free ESA account key, so not wired in yet", "off"),
    ("ESA WorldCover land cover", "Forest / water / city land map. No public point lookup answered from here, so not wired in yet", "off"),
]


def source_list(firms_ready=False):
    out = []
    for name, what, status in SOURCES:
        shown = status
        if name.startswith("NASA FIRMS"):
            shown = "live" if firms_ready else "key"
        out.append({"name": name, "what": what, "status": shown})
    return out


def needs_firms_key():
    return "FIRMS_MAP_KEY is not set. Get a free key at https://firms.modaps.eosdis.nasa.gov/api/area/ , put FIRMS_MAP_KEY=... in .env, then run: python src/predict_forecast.py"
