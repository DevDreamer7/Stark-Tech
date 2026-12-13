"""Nepali SMS alert generator.

Composes a short Nepali Unicode message from the high-risk districts of one
day and the smoke plumes that reach a city, plus an English translation.
"""

from __future__ import annotations

SMS_TARGET_CHARS = 160
SMS_HARD_LIMIT = 200

DISTRICT_NP = {
    "Kanchanpur": "कञ्चनपुर",
    "Kailali": "कैलाली",
    "Bardiya": "बर्दिया",
    "Banke": "बाँके",
    "Surkhet": "सुर्खेत",
    "Dang": "दाङ",
    "Pyuthan": "प्युठान",
    "Gulmi": "गुल्मी",
    "Palpa": "पाल्पा",
    "Nawalparasi": "नवलपरासी",
    "Nawalpur": "नवलपुर",
    "Chitwan": "चितवन",
    "Makwanpur": "मकवानपुर",
    "Bara": "बारा",
    "Rautahat": "रौतहट",
    "Mahottari": "महोत्तरी",
    "Kathmandu": "काठमाडौं",
    "Sindhuli": "सिन्धुली",
    "Udayapur": "उदयपुर",
    "Okhaldhunga": "ओखलढुङ्गा",
    "Dhankuta": "धनकुटा",
    "Morang": "मोरङ",
    "Jhapa": "झापा",
    "Taplejung": "ताप्लेजुङ",
    "Kapilvastu": "कपिलवस्तु",
    "Kaski": "कास्की",
    "Achham": "अछाम",
    "Arghakhanchi": "अर्घाखाँची",
    "Baitadi": "बैतडी",
    "Bajhang": "बझाङ",
    "Bajura": "बाजुरा",
    "Bhaktapur": "भक्तपुर",
    "Bhojpur": "भोजपुर",
    "Darchula": "दार्चुला",
    "Dhading": "धादिङ",
    "Dhanusha": "धनुषा",
    "Dolakha": "दोलखा",
    "Dolpa": "डोल्पा",
    "Doti": "डोटी",
    "Gorkha": "गोरखा",
    "Humla": "हुम्ला",
    "Ilam": "इलाम",
    "Jajarkot": "जाजरकोट",
    "Jumla": "जुम्ला",
    "Kalikot": "कालीकोट",
    "Manang": "मनाङ",
    "Mugu": "मुगु",
    "Mustang": "मुस्ताङ",
    "Myagdi": "म्याग्दी",
    "Parsa": "पर्सा",
    "Ramechhap": "रामेछाप",
    "Rasuwa": "रसुवा",
    "Rukum": "रुकुम",
    "Rupandehi": "रुपन्देही",
    "Salyan": "सल्यान",
    "Sankhuwasabha": "संखुवासभा",
    "Saptari": "सप्तरी",
    "Sarlahi": "सर्लाही",
    "Sindhupalchok": "सिन्धुपाल्चोक",
    "Siraha": "सिरहा",
    "Sunsari": "सुनसरी",
}

CITY_NP = {
    "Kathmandu": "काठमाडौं",
    "Birgunj": "वीरगन्ज",
    "Biratnagar": "विराटनगर",
    "Nepalgunj": "नेपालगन्ज",
    "Butwal": "बुटवल",
}

ADVICE_NP_FULL = "बालबालिका र वृद्धलाई घरभित्र बस्न अनुरोध।"
ADVICE_NP_SHORT = "बालबालिका र वृद्ध घरभित्र बस्नुहोस्।"
ADVICE_EN_FULL = "Children and older people are advised to stay indoors."
ADVICE_EN_SHORT = "Children and older people should stay indoors."

ADVICE_RANK = {"none": 0, "short": 1, "full": 2}


def _district_np(name: str) -> str:
    return DISTRICT_NP.get(name, name)


def _city_np(name: str) -> str:
    return CITY_NP.get(name, name)


def _hours(eta) -> str:
    eta = float(eta or 0.0)
    return "1" if eta < 1.0 else "%d" % round(eta)


def _loc_np(names, truncated: bool) -> str:
    """Nepali locative phrase: 'चितवनमा', 'चितवन र बारामा'."""
    if not names:
        return ""
    if truncated:
        return ", ".join(names) + " लगायतका जिल्लामा"
    if len(names) == 1:
        return names[0] + "मा"
    return ", ".join(names[:-1]) + " र " + names[-1] + "मा"


def _loc_en(names, truncated: bool) -> str:
    if not names:
        return ""
    if truncated:
        return ", ".join(names) + " and other districts"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _cities_np(items) -> str:
    """'वीरगन्जतर्फ (~5 घण्टामा) र बुटवलतर्फ (~8 घण्टामा)'."""
    parts = ["%sतर्फ (~%s घण्टामा)" % (_city_np(name), _hours(eta)) for name, eta in items]
    return parts[0] if len(parts) == 1 else " र ".join(parts)


def _cities_en(items) -> str:
    parts = ["%s (in about %s h)" % (name, _hours(eta)) for name, eta in items]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def high_risk_districts(day):
    """Districts with at least one high-risk cell, worst first."""
    best = {}
    for cell in day.get("cells", []):
        if cell.get("risk_band") != "high":
            continue
        name = cell.get("district") or "Unknown"
        best[name] = max(best.get(name, 0.0), float(cell.get("risk_score") or 0.0))
    return [name for name, _ in sorted(best.items(), key=lambda kv: -kv[1])]


def city_etas(plumes):
    """Map each flagged city to its shortest ETA, soonest first."""
    best = {}
    for plume in plumes:
        city = plume.get("target_city")
        if not city:
            continue
        eta = float(plume.get("eta_hours") or 0.0)
        if city not in best or eta < best[city]:
            best[city] = eta
    return sorted(best.items(), key=lambda kv: kv[1])


def compose_alert(day, plumes):
    """Build the SMS for one forecast day.

    Returns the Nepali text, an English translation, the flagged districts
    and cities, and the character count.
    """
    districts = high_risk_districts(day)
    city_items = city_etas(plumes)
    cities = [name for name, _ in city_items]

    variants = _build_variants(
        districts,
        [_district_np(name) for name in districts],
        city_items,
        [(_city_np(name), eta) for name, eta in city_items],
    )
    sms, sms_en = _fit(variants)

    return {
        "date": day.get("date"),
        "day_offset": day.get("day_offset"),
        "sms": sms,
        "sms_en": sms_en,
        "char_count": len(sms),
        "limit": SMS_TARGET_CHARS,
        "districts": districts,
        "cities": cities,
        "has_high_risk": bool(districts),
        "has_smoke": bool(cities),
    }


def _build_variants(districts, np_districts, city_items, np_cities):
    """All candidate messages, best first.

    A message that names real districts beats one that ends with "and other
    districts"; a health advice sentence beats a bare warning.
    """
    ranked = []

    def add(np_text, en_text, truncated=False, advice="none", dcount=0, ccount=0):
        # More districts and cities first, then the longer advice sentence;
        # a shortened list only breaks ties.
        key = (-ADVICE_RANK[advice], -dcount, -ccount, 1 if truncated else 0)
        ranked.append((key, np_text, en_text))

    if np_districts and np_cities:
        for dcount in (3, 2, 1):
            shown = np_districts[:dcount]
            truncated = dcount < len(np_districts)
            d_np = _loc_np(shown, truncated)
            d_en = _loc_en(districts[:dcount], truncated)
            for ccount in (2, 1):
                c_np = _cities_np(np_cities[:ccount])
                c_en = _cities_en(city_items[:ccount])
                for advice in ("full", "short", "none"):
                    if advice == "full":
                        np_text = ("\u26a0\ufe0f उच्च जोखिम: %s डढेलोको उच्च जोखिम। "
                                   "धुवाँ %s आउन सक्छ। %s" % (d_np, c_np, ADVICE_NP_FULL))
                        en_text = ("High risk: high fire risk today in %s. "
                                   "Smoke may reach %s. %s" % (d_en, c_en, ADVICE_EN_FULL))
                    elif advice == "short":
                        np_text = ("\u26a0\ufe0f उच्च जोखिम: %s डढेलोको उच्च जोखिम। "
                                   "धुवाँ %s आउन सक्छ। %s" % (d_np, c_np, ADVICE_NP_SHORT))
                        en_text = ("High risk: high fire risk today in %s. "
                                   "Smoke may reach %s. %s" % (d_en, c_en, ADVICE_EN_SHORT))
                    else:
                        np_text = ("\u26a0\ufe0f उच्च जोखिम: %s डढेलोको उच्च जोखिम। "
                                   "धुवाँ %s आउन सक्छ।" % (d_np, c_np))
                        en_text = ("High risk: high fire risk today in %s. "
                                   "Smoke may reach %s." % (d_en, c_en))
                    add(np_text, en_text, truncated, advice, dcount, ccount)

    elif np_districts:
        for dcount in (3, 2, 1):
            shown = np_districts[:dcount]
            truncated = dcount < len(np_districts)
            d_np = _loc_np(shown, truncated)
            d_en = _loc_en(districts[:dcount], truncated)
            for advice in ("full", "short", "none"):
                if advice == "full":
                    np_text = ("\u26a0\ufe0f उच्च जोखिम: %s डढेलोको उच्च जोखिम। %s"
                               % (d_np, ADVICE_NP_FULL))
                    en_text = ("High risk: high fire risk today in %s. %s"
                               % (d_en, ADVICE_EN_FULL))
                elif advice == "short":
                    np_text = ("\u26a0\ufe0f उच्च जोखिम: %s डढेलोको उच्च जोखिम। %s"
                               % (d_np, ADVICE_NP_SHORT))
                    en_text = ("High risk: high fire risk today in %s. %s"
                               % (d_en, ADVICE_EN_SHORT))
                else:
                    np_text = "\u26a0\ufe0f उच्च जोखिम: %s डढेलोको उच्च जोखिम।" % d_np
                    en_text = "High risk: high fire risk today in %s." % d_en
                add(np_text, en_text, truncated, advice, dcount, 0)

    elif np_cities:
        c_np = _cities_np(np_cities[:2])
        c_en = _cities_en(city_items[:2])
        add("\u26a0\ufe0f धुवाँ सूचना: धुवाँ %s आउन सक्छ। %s" % (c_np, ADVICE_NP_FULL),
            "Smoke notice: smoke may reach %s. %s" % (c_en, ADVICE_EN_FULL),
            False, "full", 0, 2)
        add("\u26a0\ufe0f धुवाँ सूचना: धुवाँ %s आउन सक्छ। %s" % (c_np, ADVICE_NP_SHORT),
            "Smoke notice: smoke may reach %s. %s" % (c_en, ADVICE_EN_SHORT),
            False, "short", 0, 2)

    if not ranked:
        return [("\u2705 आज नेपालमा डढेलोको उच्च जोखिम छैन। सतर्क रहनुहोस्।",
                 "No high fire risk in Nepal today. Stay alert.")]

    ranked.sort(key=lambda item: item[0])
    return [(np_text, en_text) for _, np_text, en_text in ranked]


def _fit(variants):
    """Pick the best variant that fits the SMS target length."""
    for np_text, en_text in variants:
        if len(np_text) <= SMS_TARGET_CHARS:
            return np_text, en_text

    np_text, en_text = min(variants, key=lambda item: len(item[0]))
    if len(np_text) > SMS_HARD_LIMIT:
        np_text = np_text[: SMS_HARD_LIMIT - 1] + "…"
    return np_text, en_text
