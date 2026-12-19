"""Generate reproducible, entirely synthetic site, species and recovery records."""
import argparse
import numpy as np
import pandas as pd

from config import (DATA_DIR, SEED, LAND_TYPES, ELIGIBLE, SPECIES,
                    SITE_FEATURES, DENSITIES, MAINTENANCE_LEVELS, YEARS)


def compatibility(site, species):
    """Mock compatibility function; replaces unavailable field observations."""
    optimum = np.array(SPECIES[species], dtype=float)
    values = np.array([site["rainfall_mm"], site["temperature_c"],
                       site["soil_ph"], site["clay_pct"], site["elevation_m"]])
    scales = np.array([1050, 8, 1.8, 25, 850])
    distance = np.mean(((values - optimum) / scales) ** 2)
    return float(np.exp(-1.25 * distance))


def generate_sites(n, rng):
    land = rng.choice(LAND_TYPES, n, p=[.72, .07, .04, .06, .05, .04, .02])
    sites = pd.DataFrame({
        "site_id": [f"DEMO-{i:04}" for i in range(1, n + 1)],
        "latitude": rng.uniform(16.1, 20.5, n).round(5),
        "longitude": rng.uniform(73.4, 76.5, n).round(5),
        "land_type": land,
        "rainfall_mm": rng.uniform(650, 3200, n).round(1),
        "temperature_c": rng.uniform(19, 32, n).round(1),
        "soil_ph": rng.uniform(5.0, 8.2, n).round(2),
        "organic_carbon_pct": rng.uniform(.3, 3.5, n).round(2),
        "clay_pct": rng.uniform(10, 55, n).round(1),
        "elevation_m": rng.uniform(80, 1400, n).round(0),
        "slope_deg": rng.uniform(0, 36, n).round(1),
        "initial_cover_pct": rng.uniform(5, 35, n).round(1),
    })
    # Scores only for eligible synthetic land types.
    rain = np.exp(-((sites.rainfall_mm - 1800) / 1300) ** 2)
    ph = np.exp(-((sites.soil_ph - 6.7) / 1.5) ** 2)
    soil = np.clip(sites.organic_carbon_pct / 3, 0, 1)
    slope = 1 - sites.slope_deg / 45
    thermal = np.exp(-((sites.temperature_c - 25) / 8) ** 2)
    score = 100 * (.27 * rain + .20 * ph + .20 * soil + .18 * slope + .15 * thermal)
    sites["suitability_score"] = np.where(
        sites.land_type == ELIGIBLE,
        np.clip(score + rng.normal(0, 3, n), 0, 100).round(2),
        np.nan,
    )
    return sites


def generate_species(sites, rng):
    rows = []
    for site in sites.to_dict("records"):
        if site["land_type"] != ELIGIBLE:
            continue
        for name in SPECIES:
            match = compatibility(site, name)
            survival = np.clip(12 + 79 * match + 4 * site["organic_carbon_pct"]
                               - .23 * site["slope_deg"] + rng.normal(0, 5), 5, 98)
            rows.append({"site_id": site["site_id"],
                         **{f: site[f] for f in SITE_FEATURES},
                         "species": name, "survival_3yr_pct": round(float(survival), 2)})
    return pd.DataFrame(rows)


def generate_recovery(sites, rng, strategies_per_site=10):
    rows = []
    for site in sites.to_dict("records"):
        if site["land_type"] != ELIGIBLE:
            continue
        for i in range(strategies_per_site):
            count = int(rng.integers(1, 5))
            mix = sorted(rng.choice(list(SPECIES), count, replace=False).tolist())
            match = float(np.mean([compatibility(site, sp) for sp in mix]))
            density = int(rng.choice(DENSITIES))
            maintenance = str(rng.choice(MAINTENANCE_LEVELS))
            # Mock saturation curve, with random strategy-level noise.
            density_effect = 1 - abs(density - 800) / 1000
            quality = site["suitability_score"] / 100
            enhanced = int(maintenance == "Enhanced")
            rate = max(.015, .018 + .055 * quality + .062 * match
                       + .006 * (count - 1) + .012 * density_effect
                       + .012 * enhanced + rng.normal(0, .009))
            ceiling = float(np.clip(45 + 23 * quality + 17 * match
                                    + 2 * (count - 1) + 3 * enhanced
                                    + rng.normal(0, 3), 50, 98))
            initial = site["initial_cover_pct"]
            curve = ceiling - (ceiling - initial) * np.exp(-rate * np.array(YEARS))
            # Measurement noise; year zero is the measured initial condition.
            curve = np.maximum.accumulate(np.clip(curve + rng.normal(0, 1.2, len(YEARS)), initial, 100))
            curve[0] = initial
            for year, cover in zip(YEARS, curve):
                rows.append({
                    "site_id": site["site_id"],
                    "strategy_id": f"{site['site_id']}-S{i+1:02}",
                    **{f: site[f] for f in SITE_FEATURES},
                    "species_mix": "|".join(mix),
                    "species_count": count, "mix_compatibility": round(match, 5),
                    "density_per_ha": density, "maintenance": maintenance,
                    "year": year, "vegetation_cover_pct": round(float(cover), 2),
                })
    return pd.DataFrame(rows)


def generate_all(n=450, seed=SEED, output_dir=DATA_DIR):
    if n < 50:
        raise ValueError("Generate at least 50 sites for a meaningful demo split.")
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    sites = generate_sites(n, rng)
    species = generate_species(sites, rng)
    recovery = generate_recovery(sites, rng)
    for name, frame in [("sites", sites), ("species_trials", species), ("recovery", recovery)]:
        frame.to_csv(output_dir / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(frame):,} synthetic rows")
    return sites, species, recovery


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", type=int, default=450)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate_all(args.sites, args.seed)
