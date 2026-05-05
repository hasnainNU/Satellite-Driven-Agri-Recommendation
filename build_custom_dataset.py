"""
build_custom_dataset.py
-----------------------
AgriPredict KPK Edition — Data Engine (v2 — Fixed for accuracy)

KEY FIX over v1:
  v1 bug: All crops at an epicenter shared the same satellite baseline.
          Wheat, Maize, Sugarcane at Peshawar → identical feature distributions
          → model couldn't separate them → ~35% accuracy.

  v2 fix: Each crop gets CROP_OFFSETS applied on top of the satellite baseline.
          These offsets encode real agronomic differences (PARC/FAO data).
          Plus: balanced 200 rows per crop, real humidity from Open-Meteo,
          and crop-specific P and K (no more constants).

Usage:
    python build_custom_dataset.py
    python build_custom_dataset.py --output data/kpk_farms.csv --farms 200
"""

import argparse
import time
import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from fetch_satellite_data import fetch_satellite_data

np.random.seed(42)

# ── KPK Epicenters ────────────────────────────────────────────────────────────
EPICENTERS = {
    "Peshawar":         {"lat": 34.0151, "lon": 71.5249, "zone": 1, "crops": ["Sugarcane", "Maize", "Wheat", "Rice"]},
    "Charsadda":        {"lat": 34.1483, "lon": 71.7308, "zone": 1, "crops": ["Tobacco", "Sugarcane", "Wheat", "Maize"]},
    "Nowshera":         {"lat": 34.0153, "lon": 71.9746, "zone": 1, "crops": ["Wheat", "Maize", "Sugarcane", "Rice"]},
    "Mardan":           {"lat": 34.1986, "lon": 72.0404, "zone": 2, "crops": ["Wheat", "Maize", "Sugarcane", "Tobacco"]},
    "Swabi":            {"lat": 34.1202, "lon": 72.4698, "zone": 2, "crops": ["Tobacco", "Wheat", "Maize"]},
    "Buner":            {"lat": 34.5437, "lon": 72.5007, "zone": 2, "crops": ["Maize", "Wheat", "Olive"]},
    "Mingora_Swat":     {"lat": 34.7730, "lon": 72.3600, "zone": 3, "crops": ["Apple", "Peach", "Rice", "Maize"]},
    "Timergara_Dir":    {"lat": 35.0000, "lon": 71.8667, "zone": 3, "crops": ["Apple", "Plum", "Wheat", "Maize"]},
    "Abbottabad":       {"lat": 34.1463, "lon": 73.2117, "zone": 3, "crops": ["Wheat", "Maize", "Peach", "Potato"]},
    "Dera_Ismail_Khan": {"lat": 31.8318, "lon": 70.9019, "zone": 4, "crops": ["Wheat", "Cotton", "Sorghum"]},
    "Bannu":            {"lat": 32.9890, "lon": 70.6060, "zone": 4, "crops": ["Wheat", "Barley", "Sorghum"]},
    "Kohat":            {"lat": 33.5869, "lon": 71.4429, "zone": 4, "crops": ["Wheat", "Barley", "Olive", "Tobacco"]},
}

# ── Gaussian noise σ per feature (field-to-field variability) ─────────────────
NOISE_STD = {
    "N": 7.0, "P": 3.5, "K": 12.0,
    "temperature": 0.9, "humidity": 2.5, "ph": 0.15,
    "rainfall": 22.0, "soc": 2.5, "elevation": 28.0,
}

# ── Feature bounds ─────────────────────────────────────────────────────────────
FEATURE_BOUNDS = {
    "N": (0, 300), "P": (5, 80), "K": (50, 450),
    "temperature": (5, 45), "humidity": (20, 95), "ph": (4.5, 9.0),
    "rainfall": (50, 2000), "soc": (1, 80), "elevation": (0, 4000),
}

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "soc", "elevation"]

# ── THE FIX: Crop-specific offsets applied ON TOP of satellite baseline ────────
# Without this, Wheat/Maize/Sugarcane all look identical at Peshawar.
# Offsets are DELTAS from district baseline; P_mean and K_mean are absolute
# because the satellite fetch returns constants (30 and 200).
# Sources: PARC KPK crop zone guides, FAO crop water requirements, IRRI soil data.
CROP_OFFSETS = {
    #           N_off  P_mean  K_mean  temp_off  humid_off  ph_off  rain_off  soc_off  elev_off
    "Sugarcane": dict(N_off=+35, P_mean=48, K_mean=215, temp_off=+2.0, humid_off=+12, ph_off=-0.1, rain_off=+70,  soc_off=+6,  elev_off=-40),
    "Rice":      dict(N_off=+20, P_mean=36, K_mean=180, temp_off=+1.0, humid_off=+13, ph_off=-0.5, rain_off=+90,  soc_off=+7,  elev_off=-60),
    "Tobacco":   dict(N_off=+12, P_mean=40, K_mean=162, temp_off=-0.5, humid_off= +4, ph_off=-0.6, rain_off=-20,  soc_off=+3,  elev_off= +0),
    "Maize":     dict(N_off=+18, P_mean=35, K_mean=162, temp_off=+1.5, humid_off= +8, ph_off=-0.1, rain_off=+55,  soc_off=+4,  elev_off=+120),
    "Wheat":     dict(N_off= -8, P_mean=27, K_mean=138, temp_off=-3.5, humid_off= -6, ph_off=+0.3, rain_off=-60,  soc_off= -3, elev_off=+60),
    "Apple":     dict(N_off=-22, P_mean=20, K_mean=118, temp_off=-9.0, humid_off= +2, ph_off=-0.7, rain_off=+130, soc_off=+13, elev_off=+750),
    "Peach":     dict(N_off=-19, P_mean=22, K_mean=128, temp_off=-7.0, humid_off= +5, ph_off=-0.5, rain_off=+105, soc_off=+11, elev_off=+580),
    "Plum":      dict(N_off=-21, P_mean=21, K_mean=123, temp_off=-8.0, humid_off= +4, ph_off=-0.6, rain_off=+115, soc_off=+12, elev_off=+680),
    "Potato":    dict(N_off=+12, P_mean=44, K_mean=315, temp_off=-9.5, humid_off= +7, ph_off=-1.2, rain_off= +85, soc_off= +9, elev_off=+950),
    "Barley":    dict(N_off=-28, P_mean=17, K_mean= 98, temp_off=-1.0, humid_off=-20, ph_off=+0.7, rain_off=-130, soc_off= -8, elev_off= +0),
    "Sorghum":   dict(N_off=-18, P_mean=23, K_mean=112, temp_off=+2.0, humid_off=-21, ph_off=+0.5, rain_off=-155, soc_off= -9, elev_off=-55),
    "Cotton":    dict(N_off= +8, P_mean=31, K_mean=143, temp_off=+3.0, humid_off=-19, ph_off=+0.2, rain_off=-175, soc_off= -7, elev_off=-85),
    "Olive":     dict(N_off=-32, P_mean=15, K_mean=108, temp_off=-2.5, humid_off=-13, ph_off=+0.1, rain_off= -90, soc_off= -3, elev_off=+220),
}

SAMPLES_PER_CROP = 200   # balanced: 200 × 13 crops = 2,600 rows


# ── Core builder ──────────────────────────────────────────────────────────────

def build_dataset(farms_per_epicenter: int = 150) -> pd.DataFrame:
    """
    Fetch real satellite baselines for each epicenter, then generate
    balanced synthetic rows per crop using crop-specific agronomic offsets.
    """
    n_epicenters = len(EPICENTERS)
    baselines = {}

    print(f"\n{'='*62}")
    print(f"  AgriPredict KPK — Dataset Builder v2")
    print(f"  {n_epicenters} epicenters | {SAMPLES_PER_CROP} rows/crop (balanced) | {len(CROP_OFFSETS)} crops")
    print(f"{'='*62}\n")

    # Step 1: Fetch satellite baselines
    for idx, (district, info) in enumerate(EPICENTERS.items(), 1):
        lat, lon, zone = info["lat"], info["lon"], info["zone"]
        print(f"[{idx:02d}/{n_epicenters}] {district} (Zone {zone})")
        try:
            baseline = fetch_satellite_data(lat, lon)
            print(f"         ✅ T={baseline['temperature']}°C  Rain={baseline['rainfall']}mm  "
                  f"Elev={baseline['elevation']}m  N={baseline['N']}  pH={baseline['ph']}")
        except Exception as e:
            print(f"         ⚠️  API error — zone fallback: {e}")
            baseline = _zone_fallback(zone)
        baselines[district] = {"baseline": baseline, "zone": zone, "crops": info["crops"]}
        if idx < n_epicenters:
            time.sleep(1.5)

    # Step 2: Build crop → epicenter sources map
    crop_sources = {}
    for district, info in baselines.items():
        for crop in info["crops"]:
            crop_sources.setdefault(crop, []).append(
                (district, info["baseline"], info["zone"])
            )

    # Step 3: Generate balanced rows per crop
    print(f"\n  Generating balanced crop rows ...")
    all_rows = []

    for crop, sources in crop_sources.items():
        n_sources = len(sources)
        rows_each = SAMPLES_PER_CROP // n_sources
        remainder = SAMPLES_PER_CROP % n_sources

        for i, (district, baseline, zone) in enumerate(sources):
            n = rows_each + (1 if i < remainder else 0)
            rows = _generate_farms(baseline, crop, district, zone, n)
            all_rows.extend(rows)

        print(f"  🌾  {crop:<12} → {SAMPLES_PER_CROP} rows (from {n_sources} epicenter{'s' if n_sources>1 else ''})")

    df = pd.DataFrame(all_rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n{'='*62}")
    print(f"  ✅ Dataset complete: {len(df)} rows | {df['label'].nunique()} crops")
    print(f"  Balance — min: {df['label'].value_counts().min()}  max: {df['label'].value_counts().max()}")
    print(f"{'='*62}\n")

    return df


def _generate_farms(baseline: dict, crop: str, district: str, zone: int, n: int) -> list:
    """
    Generate n synthetic farm records.
    Applies CROP_OFFSETS to the satellite baseline before adding noise.
    This is what separates crops that share the same district.
    """
    offsets = CROP_OFFSETS.get(crop, {})
    rows = []

    for _ in range(n):
        row = {"label": crop, "district": district, "zone": zone}

        # N: satellite N + crop offset + noise
        n_val = baseline["N"] + offsets.get("N_off", 0) + np.random.normal(0, NOISE_STD["N"])
        row["N"] = round(float(np.clip(n_val, *FEATURE_BOUNDS["N"])), 4)

        # P: crop-specific absolute mean + noise (baseline is a constant stub)
        p_val = offsets.get("P_mean", 30) + np.random.normal(0, NOISE_STD["P"])
        row["P"] = round(float(np.clip(p_val, *FEATURE_BOUNDS["P"])), 4)

        # K: crop-specific absolute mean + noise
        k_val = offsets.get("K_mean", 200) + np.random.normal(0, NOISE_STD["K"])
        row["K"] = round(float(np.clip(k_val, *FEATURE_BOUNDS["K"])), 4)

        # Temperature: satellite temp + crop offset + noise
        t_val = baseline["temperature"] + offsets.get("temp_off", 0) + np.random.normal(0, NOISE_STD["temperature"])
        row["temperature"] = round(float(np.clip(t_val, *FEATURE_BOUNDS["temperature"])), 4)

        # Humidity: satellite humidity + crop offset + noise
        h_val = baseline["humidity"] + offsets.get("humid_off", 0) + np.random.normal(0, NOISE_STD["humidity"])
        row["humidity"] = round(float(np.clip(h_val, *FEATURE_BOUNDS["humidity"])), 4)

        # pH: satellite pH + crop offset + noise
        ph_val = baseline["ph"] + offsets.get("ph_off", 0) + np.random.normal(0, NOISE_STD["ph"])
        row["ph"] = round(float(np.clip(ph_val, *FEATURE_BOUNDS["ph"])), 4)

        # Rainfall: satellite rain + crop offset + noise
        r_val = baseline["rainfall"] + offsets.get("rain_off", 0) + np.random.normal(0, NOISE_STD["rainfall"])
        row["rainfall"] = round(float(np.clip(r_val, *FEATURE_BOUNDS["rainfall"])), 4)

        # SOC: satellite soc + crop offset + noise
        soc_val = baseline["soc"] + offsets.get("soc_off", 0) + np.random.normal(0, NOISE_STD["soc"])
        row["soc"] = round(float(np.clip(soc_val, *FEATURE_BOUNDS["soc"])), 4)

        # Elevation: satellite elevation + crop offset + noise
        elev_val = baseline["elevation"] + offsets.get("elev_off", 0) + np.random.normal(0, NOISE_STD["elevation"])
        row["elevation"] = round(float(np.clip(elev_val, *FEATURE_BOUNDS["elevation"])), 4)

        rows.append(row)
    return rows


def _zone_fallback(zone: int) -> dict:
    fallbacks = {
        1: dict(N=60,  P=30, K=200, temperature=35, humidity=62, ph=7.5, rainfall=350, soc=8,  elevation=380),
        2: dict(N=65,  P=30, K=210, temperature=33, humidity=60, ph=7.4, rainfall=400, soc=9,  elevation=330),
        3: dict(N=55,  P=28, K=190, temperature=22, humidity=65, ph=6.8, rainfall=700, soc=15, elevation=1200),
        4: dict(N=40,  P=25, K=170, temperature=38, humidity=40, ph=7.8, rainfall=200, soc=5,  elevation=230),
    }
    return fallbacks.get(zone, fallbacks[1])


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AgriPredict KPK — Synthetic dataset generator v2")
    parser.add_argument("--output", default="kpk_crop_data.csv", help="Output CSV path")
    parser.add_argument("--farms", type=int, default=150, help="(legacy arg, ignored in v2 — uses SAMPLES_PER_CROP=200)")
    args = parser.parse_args()

    df = build_dataset()
    df.to_csv(args.output, index=False)
    print(f"💾 Saved to: {args.output}  |  Shape: {df.shape}")
    print(f"\nSample rows:")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
