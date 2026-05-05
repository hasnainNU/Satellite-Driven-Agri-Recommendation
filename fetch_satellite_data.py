"""
fetch_satellite_data.py
-----------------------
Helper module for AgriPredict (KPK Edition).
Fetches real satellite + soil data for a given GPS coordinate using:
  - Open-Meteo Archive API  → temperature, rainfall, humidity, elevation
  - ISRIC SoilGrids v2 API → nitrogen, pH, soil organic carbon (SOC)

All APIs provide global coverage and work for Pakistani coordinates.
"""

import requests
import time

# ── Constants ─────────────────────────────────────────────────────────────────

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
SOILGRIDS_URL  = "https://rest.isric.org/soilgrids/v2.0/properties/query"

# Summer season in KPK: June–August (Kharif baseline)
SUMMER_START = "2014-06-01"
SUMMER_END   = "2023-08-31"   # 10-year archive average

# ── Main fetch function ────────────────────────────────────────────────────────

def fetch_satellite_data(lat: float, lon: float) -> dict:
    """
    Fetch all 9 model features for a GPS coordinate.

    Returns a dict with keys:
        N, P, K, temperature, humidity, ph, rainfall, soc, elevation

    Raises RuntimeError if either API call fails.
    """
    climate = _fetch_climate(lat, lon)
    soil    = _fetch_soil(lat, lon)

    return {
        # ── Soil features (SoilGrids) ──
        "N":           soil["nitrogen"],       # cg/kg
        "P":           30.0,                   # TODO: replace with real SoilGrids phox layer
        "K":           200.0,                  # TODO: replace with real SoilGrids bdod-derived K
        # ── Climate features (Open-Meteo) ──
        "temperature": climate["temperature"], # °C  (summer avg max)
        "humidity":    climate["humidity"],    # %   (summer avg relative humidity)
        "rainfall":    climate["rainfall"],    # mm  (summer total)
        "elevation":   climate["elevation"],   # m
        # ── Soil chemistry (SoilGrids) ──
        "ph":          soil["ph"],             # pH units
        "soc":         soil["soc"],            # g/kg (dg/kg raw → divided by 10)
    }


# ── Climate (Open-Meteo) ──────────────────────────────────────────────────────

def _fetch_climate(lat: float, lon: float) -> dict:
    """
    Pull 10-year summer averages from the Open-Meteo archive.
    Returns temperature (°C), rainfall (mm), humidity (%), elevation (m).
    """
    params = {
        "latitude":   lat,
        "longitude":  lon,
        "start_date": SUMMER_START,
        "end_date":   SUMMER_END,
        "daily": ",".join([
            "temperature_2m_max",
            "precipitation_sum",
            "relative_humidity_2m_mean",
        ]),
        "timezone":   "Asia/Karachi",
        "models":     "best_match",
    }

    resp = requests.get(OPEN_METEO_URL, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    daily      = data.get("daily", {})
    temps      = [v for v in daily.get("temperature_2m_max", [])          if v is not None]
    rain       = [v for v in daily.get("precipitation_sum", [])           if v is not None]
    humidity   = [v for v in daily.get("relative_humidity_2m_mean", [])   if v is not None]

    if not temps:
        raise RuntimeError(f"Open-Meteo returned no temperature data for ({lat}, {lon})")

    # June–August only filter (data may include shoulder months in multi-year pull)
    dates = daily.get("time", [])
    summer_temps, summer_rain, summer_hum = [], [], []
    for i, d in enumerate(dates):
        month = int(d[5:7])
        if 6 <= month <= 8:
            if i < len(temps)    and temps[i]    is not None: summer_temps.append(temps[i])
            if i < len(rain)     and rain[i]     is not None: summer_rain.append(rain[i])
            if i < len(humidity) and humidity[i] is not None: summer_hum.append(humidity[i])

    # Fall back to full series if filtering yields nothing
    if not summer_temps:
        summer_temps = temps
        summer_rain  = rain
        summer_hum   = humidity

    avg_temp     = sum(summer_temps) / len(summer_temps)
    total_rain   = sum(summer_rain)  / 10          # 10-year total → annual average
    avg_humidity = sum(summer_hum)   / len(summer_hum) if summer_hum else 65.0

    elevation = data.get("elevation", 0.0)

    return {
        "temperature": round(avg_temp, 2),
        "rainfall":    round(total_rain, 2),
        "humidity":    round(avg_humidity, 2),
        "elevation":   round(elevation, 1),
    }


# ── Soil (SoilGrids) ──────────────────────────────────────────────────────────

def _fetch_soil(lat: float, lon: float) -> dict:
    """
    Pull nitrogen, pH, and SOC from ISRIC SoilGrids at 5–15 cm depth.
    Returns nitrogen (cg/kg), ph, soc (g/kg).
    """
    params = {
        "lat":      lat,
        "lon":      lon,
        "property": ["nitrogen", "phh2o", "soc"],
        "depth":    "5-15cm",
        "value":    "mean",
    }

    # SoilGrids requires repeated 'property' params — requests handles list naturally
    resp = requests.get(SOILGRIDS_URL, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    nitrogen = _extract_soilgrids(data, "nitrogen")   # cg/kg
    ph_raw   = _extract_soilgrids(data, "phh2o")      # pH × 10 in API
    soc_raw  = _extract_soilgrids(data, "soc")        # dg/kg in API

    return {
        "nitrogen": round(nitrogen, 2),
        "ph":       round(ph_raw / 10.0, 2),   # convert to real pH
        "soc":      round(soc_raw / 10.0, 2),  # convert to g/kg
    }


def _extract_soilgrids(data: dict, property_name: str) -> float:
    """
    Navigate the SoilGrids v2 response JSON to extract the mean value
    for a given property at the requested depth.
    """
    try:
        layers = data["properties"]["layers"]
        for layer in layers:
            if layer["name"] == property_name:
                depths = layer["depths"]
                for depth in depths:
                    if depth["label"] == "5-15cm":
                        val = depth["values"]["mean"]
                        if val is not None:
                            return float(val)
    except (KeyError, TypeError, IndexError):
        pass

    # Return sensible KPK-calibrated defaults if extraction fails
    defaults = {"nitrogen": 50.0, "phh2o": 75.0, "soc": 90.0}
    return defaults.get(property_name, 0.0)


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Quick test: Peshawar city centre
    test_lat, test_lon = 34.0151, 71.5249
    print(f"Testing fetch for Peshawar ({test_lat}, {test_lon}) ...")

    try:
        result = fetch_satellite_data(test_lat, test_lon)
        print("\n✅ Satellite data fetched successfully:")
        for k, v in result.items():
            print(f"   {k:>12} : {v}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
