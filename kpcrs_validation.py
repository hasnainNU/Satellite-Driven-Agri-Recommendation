"""
kpcrs_validation.py
-------------------
AgriPredict KPK Edition — Validation Module

Provides district-level crop validation for KPK using:
  Primary:  KP Crop Reporting Service (crs.kp.gov.pk) — live data when available
  Fallback: PARC static JSON — pre-populated from Pakistan Agricultural Research Council
            crop zone suitability publications

Also handles:
  - Reverse geocoding (lat/lon → KPK district) via Nominatim
  - Agro-zone detection (which of the 4 zones a coordinate falls in)
"""

import requests
import os

# ── Nominatim reverse geocoding ───────────────────────────────────────────────

NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"

def get_district(lat: float, lon: float) -> str:
    """
    Reverse geocode a GPS coordinate to a KPK district name.
    Returns district string (e.g. "Swabi", "Peshawar") or "Unknown".
    """
    try:
        headers = {"User-Agent": "AgriPredict-KPK/1.0 (crop prediction research)"}
        params  = {"lat": lat, "lon": lon, "format": "json", "addressdetails": 1}
        resp    = requests.get(NOMINATIM_URL, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        addr = resp.json().get("address", {})

        # Nominatim field priority for Pakistani districts
        for field in ["county", "state_district", "district", "city", "town", "village"]:
            if field in addr and addr[field]:
                name = addr[field]
                # Strip common suffixes like "District" or "Zila"
                for suffix in [" District", " district", " Zila", " zila"]:
                    name = name.replace(suffix, "")
                return name.strip()
    except Exception:
        pass
    return "Unknown"


def get_agro_zone(lat: float, lon: float, district: str) -> dict:
    """
    Determine which of the 4 KPK agro-ecological zones a coordinate falls in.
    Uses district name first, then falls back to rough elevation/lat heuristics.

    Returns dict: { zone_id, zone_name, zone_description }
    """
    district_lower = district.lower()

    zone_map = {
        # Zone 1 — Peshawar Valley
        1: {
            "districts": ["peshawar", "charsadda", "nowshera"],
            "name":      "Peshawar Valley",
            "desc":      "Low elevation plains · 350–450m · Hot summers, mild winters",
            "color":     "#d4a017",
        },
        # Zone 2 — Mardan / Swabi Belt
        2: {
            "districts": ["mardan", "swabi", "buner"],
            "name":      "Mardan / Swabi Belt",
            "desc":      "Fertile alluvial plains · 280–400m · Tobacco heartland",
            "color":     "#52b788",
        },
        # Zone 3 — Northern Mountains
        3: {
            "districts": ["swat", "mingora", "dir", "timergara", "abbottabad",
                          "mansehra", "chitral", "shangla", "kohistan"],
            "name":      "Northern Mountains",
            "desc":      "High elevation · 600–2000m · Cool climate, fruit orchards",
            "color":     "#2d6a4f",
        },
        # Zone 4 — Southern Plains
        4: {
            "districts": ["dera ismail khan", "d.i. khan", "di khan", "bannu",
                          "kohat", "karak", "lakki marwat", "tank"],
            "name":      "Southern Plains (D.I. Khan Belt)",
            "desc":      "Semi-arid lowlands · 170–300m · Hot, dry, rainfed wheat",
            "color":     "#c1440e",
        },
    }

    for zone_id, info in zone_map.items():
        for d in info["districts"]:
            if d in district_lower:
                return {
                    "zone_id":    zone_id,
                    "zone_name":  info["name"],
                    "zone_desc":  info["desc"],
                    "zone_color": info["color"],
                }

    # Lat/elevation heuristic fallback
    if lat >= 34.5:
        zone_id = 3
    elif lat <= 33.0:
        zone_id = 4
    elif lon >= 72.3:
        zone_id = 2
    else:
        zone_id = 1

    info = zone_map[zone_id]
    return {
        "zone_id":    zone_id,
        "zone_name":  info["name"],
        "zone_desc":  info["desc"],
        "zone_color": info["color"],
    }


# ── KP CRS live validation ────────────────────────────────────────────────────

def get_kpcrs_crops(district: str) -> list[dict] | None:
    """
    Attempt to fetch district crop data from KP Crop Reporting Service.
    Returns list of { crop, season, rank } dicts, or None if unavailable.

    NOTE: crs.kp.gov.pk does not yet expose a public JSON API.
          This function is a stub ready to be wired up once the API
          structure is confirmed or a scraper is built.
    """
    # TODO: Wire up actual CRS API or scraper when endpoint is confirmed
    # Example structure when live:
    # resp = requests.get(
    #     "https://crs.kp.gov.pk/api/district-crops",
    #     params={"district": district, "season": "both"},
    #     timeout=10
    # )
    # return resp.json()["crops"]
    return None   # falls through to PARC static lookup


# ── PARC static fallback ──────────────────────────────────────────────────────
# Pre-populated from PARC crop zone suitability publications.
# Listed in order of dominance (index 0 = most dominant crop).

PARC_DISTRICT_CROPS = {
    # ── Zone 1: Peshawar Valley ───────────────────────────────────────────────
    "Peshawar": [
        {"crop": "Wheat",     "season": "Rabi"},
        {"crop": "Maize",     "season": "Kharif"},
        {"crop": "Sugarcane", "season": "Year-round"},
        {"crop": "Rice",      "season": "Kharif"},
    ],
    "Charsadda": [
        {"crop": "Tobacco",   "season": "Kharif"},
        {"crop": "Sugarcane", "season": "Year-round"},
        {"crop": "Wheat",     "season": "Rabi"},
        {"crop": "Maize",     "season": "Kharif"},
    ],
    "Nowshera": [
        {"crop": "Wheat",     "season": "Rabi"},
        {"crop": "Maize",     "season": "Kharif"},
        {"crop": "Sugarcane", "season": "Year-round"},
        {"crop": "Rice",      "season": "Kharif"},
    ],

    # ── Zone 2: Mardan / Swabi Belt ───────────────────────────────────────────
    "Mardan": [
        {"crop": "Wheat",     "season": "Rabi"},
        {"crop": "Tobacco",   "season": "Kharif"},
        {"crop": "Sugarcane", "season": "Year-round"},
        {"crop": "Maize",     "season": "Kharif"},
    ],
    "Swabi": [
        {"crop": "Tobacco",   "season": "Kharif"},
        {"crop": "Wheat",     "season": "Rabi"},
        {"crop": "Maize",     "season": "Kharif"},
    ],
    "Buner": [
        {"crop": "Maize",     "season": "Kharif"},
        {"crop": "Wheat",     "season": "Rabi"},
        {"crop": "Olive",     "season": "Perennial"},
    ],

    # ── Zone 3: Northern Mountains ────────────────────────────────────────────
    "Swat": [
        {"crop": "Apple",  "season": "Summer"},
        {"crop": "Peach",  "season": "Summer"},
        {"crop": "Rice",   "season": "Kharif"},
        {"crop": "Maize",  "season": "Kharif"},
    ],
    "Dir": [
        {"crop": "Apple",  "season": "Summer"},
        {"crop": "Plum",   "season": "Summer"},
        {"crop": "Wheat",  "season": "Rabi"},
        {"crop": "Maize",  "season": "Kharif"},
    ],
    "Abbottabad": [
        {"crop": "Wheat",  "season": "Rabi"},
        {"crop": "Maize",  "season": "Kharif"},
        {"crop": "Peach",  "season": "Summer"},
        {"crop": "Potato", "season": "Rabi"},
    ],

    # ── Zone 4: Southern Plains ───────────────────────────────────────────────
    "Dera Ismail Khan": [
        {"crop": "Wheat",   "season": "Rabi"},
        {"crop": "Cotton",  "season": "Kharif"},
        {"crop": "Sorghum", "season": "Kharif"},
    ],
    "Bannu": [
        {"crop": "Wheat",   "season": "Rabi"},
        {"crop": "Barley",  "season": "Rabi"},
        {"crop": "Sorghum", "season": "Kharif"},
    ],
    "Kohat": [
        {"crop": "Wheat",   "season": "Rabi"},
        {"crop": "Barley",  "season": "Rabi"},
        {"crop": "Olive",   "season": "Perennial"},
        {"crop": "Tobacco", "season": "Kharif"},
    ],
}

# Alias map for fuzzy district matching
DISTRICT_ALIASES = {
    "dera ismail khan": "Dera Ismail Khan",
    "d.i. khan":        "Dera Ismail Khan",
    "di khan":          "Dera Ismail Khan",
    "mingora":          "Swat",
    "timergara":        "Dir",
    "lower dir":        "Dir",
    "upper dir":        "Dir",
}


def get_validation_crops(district: str) -> dict:
    """
    Return crop validation data for a KPK district.

    Tries KP CRS live API first, falls back to PARC static lookup.
    Returns:
        {
          "district":  str,
          "source":    "KP CRS" | "PARC (static)",
          "crops":     [ { crop, season }, ... ]
        }
    """
    # 1. Try live CRS
    live = get_kpcrs_crops(district)
    if live:
        return {"district": district, "source": "KP CRS", "crops": live}

    # 2. Normalise district name for PARC lookup
    norm = district.strip()
    alias = DISTRICT_ALIASES.get(norm.lower())
    if alias:
        norm = alias

    # 3. Direct match
    if norm in PARC_DISTRICT_CROPS:
        return {"district": norm, "source": "PARC (static)", "crops": PARC_DISTRICT_CROPS[norm]}

    # 4. Fuzzy match (contains)
    for key in PARC_DISTRICT_CROPS:
        if key.lower() in norm.lower() or norm.lower() in key.lower():
            return {"district": key, "source": "PARC (static)", "crops": PARC_DISTRICT_CROPS[key]}

    # 5. No match — return empty
    return {"district": district, "source": "PARC (static)", "crops": []}


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_cases = [
        (34.0151, 71.5249, "Peshawar geocode test"),
        (34.7730, 72.3600, "Swat (Mingora) geocode test"),
        (31.8318, 70.9019, "D.I. Khan geocode test"),
    ]

    for lat, lon, label in test_cases:
        print(f"\n── {label} ({lat}, {lon}) ──")
        district = get_district(lat, lon)
        print(f"   District : {district}")
        zone = get_agro_zone(lat, lon, district)
        print(f"   Zone     : {zone['zone_id']} — {zone['zone_name']}")
        val = get_validation_crops(district)
        print(f"   Source   : {val['source']}")
        print(f"   Crops    : {[c['crop'] for c in val['crops']]}")
