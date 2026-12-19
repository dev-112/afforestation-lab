"""Inference and finite search over demonstration plantation scenarios."""
from itertools import combinations
import numpy as np
import pandas as pd
from config import (ELIGIBLE, SPECIES, SITE_FEATURES, SPECIES_FEATURES,
                    RECOVERY_FEATURES, DENSITIES, YEARS)
from generate_data import compatibility


def environment(site):
    return {f: float(site[f]) for f in SITE_FEATURES}


def predict_suitability(site, models):
    if site["land_type"] != ELIGIBLE:
        return None
    return float(np.clip(models["suitability"].predict(
        pd.DataFrame([environment(site)], columns=SITE_FEATURES))[0], 0, 100))


def rank_species(site, models):
    if site["land_type"] != ELIGIBLE:
        return pd.DataFrame(columns=["species", "survival_3yr_pct", "compatibility"])
    rows = [{**environment(site), "species": sp} for sp in SPECIES]
    values = np.clip(models["species"].predict(pd.DataFrame(rows)[SPECIES_FEATURES]), 0, 100)
    return pd.DataFrame({"species": list(SPECIES), "survival_3yr_pct": values,
                         "compatibility": [compatibility(site, sp) for sp in SPECIES]
                         }).sort_values("survival_3yr_pct", ascending=False, ignore_index=True)


def scenario_features(site, mix, density, maintenance):
    return {**environment(site), "species_count": len(mix),
            "mix_compatibility": float(np.mean([compatibility(site, sp) for sp in mix])),
            "density_per_ha": density, "maintenance": maintenance}


def evaluate_scenarios(site, scenarios, models, target):
    """Predict each curve, enforcing a nondecreasing toy recovery trajectory."""
    if site["land_type"] != ELIGIBLE:
        raise ValueError("This site is excluded from plantation planning.")
    if not scenarios:
        return []
    rows = [{**scenario_features(site, mix, density, maintenance), "year": year}
            for mix, density, maintenance in scenarios for year in YEARS]
    preds = models["recovery"].predict(pd.DataFrame(rows)[RECOVERY_FEATURES])
    curves = preds.reshape(len(scenarios), len(YEARS))
    results = []
    initial = float(site["initial_cover_pct"])
    for (mix, density, maintenance), curve in zip(scenarios, curves):
        curve = np.maximum.accumulate(np.clip(curve, initial, 100))
        curve[0] = initial
        hits = np.flatnonzero(curve >= target)
        results.append({"mix": tuple(mix), "density": density, "maintenance": maintenance,
                        "years_to_target": int(YEARS[hits[0]]) if len(hits) else None,
                        "cover_at_30": float(curve[-1]), "curve": curve})
    return results


def optimize(site, models, target, maintenance="Basic", min_species=2):
    """Minimize time to threshold, then favor higher final cover and lower density.
    Equal mix proportions are assumed. This is discrete search, not an ML model.
    """
    ranking = rank_species(site, models)
    if ranking.empty:
        raise ValueError("Excluded site.")
    candidates = ranking.species.tolist()
    scenarios = [(mix, density, maintenance)
                 for count in range(min_species, 5)
                 for mix in combinations(candidates, count)
                 for density in DENSITIES]
    # Separate single-species comparison under the same maintenance assumption.
    baseline = ((candidates[0],), 800, maintenance)
    evaluated = evaluate_scenarios(site, scenarios + [baseline], models, target)
    base = evaluated.pop()
    evaluated.sort(key=lambda x: (
        x["years_to_target"] is None,
        x["years_to_target"] if x["years_to_target"] is not None else 31,
        -x["cover_at_30"], x["density"], x["mix"]))
    return base, evaluated[0], evaluated, ranking
