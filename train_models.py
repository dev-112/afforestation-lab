"""Fit three Random Forest regressors; hold out whole sites, not individual rows."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split

from config import (DATA_DIR, MODEL_DIR, SEED, ELIGIBLE, SITE_FEATURES,
                    SPECIES_FEATURES, RECOVERY_FEATURES)


def make_model(features, categorical):
    numeric = [f for f in features if f not in categorical]
    transformers = [("numeric", "passthrough", numeric)]
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    return Pipeline([
        ("preprocess", ColumnTransformer(transformers)),
        ("forest", RandomForestRegressor(
            n_estimators=80, max_depth=16, min_samples_leaf=3,
            random_state=SEED, n_jobs=2)),
    ])


def train_all(data_dir=DATA_DIR, model_dir=MODEL_DIR):
    sites = pd.read_csv(data_dir / "sites.csv")
    eligible = sites.loc[sites.land_type == ELIGIBLE].copy()
    species = pd.read_csv(data_dir / "species_trials.csv")
    recovery = pd.read_csv(data_dir / "recovery.csv")
    train_ids, test_ids = train_test_split(
    eligible.site_id.unique().tolist(),
    test_size=0.2,
    random_state=SEED
)
    model_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("suitability", eligible, SITE_FEATURES, [], "suitability_score"),
        ("species", species, SPECIES_FEATURES, ["species"], "survival_3yr_pct"),
        ("recovery", recovery, RECOVERY_FEATURES, ["maintenance"], "vegetation_cover_pct"),
    ]
    metrics = {}
    for name, frame, features, categorical, target in specs:
        train = frame[frame.site_id.isin(train_ids)]
        test = frame[frame.site_id.isin(test_ids)]
        model = make_model(features, categorical)
        model.fit(train[features], train[target])
        preds = np.clip(model.predict(test[features]), 0, 100)
        metrics[name] = {
            "mae_percentage_points": float(mean_absolute_error(test[target], preds)),
            "r2": float(r2_score(test[target], preds)),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_sites": len(train_ids),
            "test_sites": len(test_ids),
        }
        joblib.dump(model, model_dir / f"{name}.joblib", compress=3)
        print(f"{name}: MAE={metrics[name]['mae_percentage_points']:.2f} pp, "
              f"R²={metrics[name]['r2']:.3f} (synthetic held-out sites)")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    train_all()
