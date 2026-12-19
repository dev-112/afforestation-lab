"""Run with python tests.py (core pipeline integration smoke test)."""
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from config import ELIGIBLE, YEARS, SPECIES
from generate_data import generate_all
from train_models import train_all
from planning import predict_suitability, rank_species, optimize, evaluate_scenarios

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sites, species, recovery = generate_all(75, 42, root / "data")
        again, _, _ = generate_all(75, 42, root / "duplicate")
        pd.testing.assert_frame_equal(sites, again)
        eligible = sites[sites.land_type == ELIGIBLE]
        excluded = sites[sites.land_type != ELIGIBLE]
        assert len(eligible) and len(excluded)
        assert len(species) == len(eligible) * len(SPECIES)
        assert len(recovery) == len(eligible) * 10 * len(YEARS)
        metrics = train_all(root / "data", root / "models")
        assert all(m["test_sites"] > 0 and np.isfinite(m["r2"]) for m in metrics.values())
        models = {name: joblib.load(root / "models" / f"{name}.joblib")
                  for name in ("suitability", "species", "recovery")}
        site = eligible.iloc[0].to_dict()
        bad = excluded.iloc[0].to_dict()
        assert predict_suitability(bad, models) is None
        assert rank_species(bad, models).empty
        assert 0 <= predict_suitability(site, models) <= 100
        base, best, candidates, ranking = optimize(site, models, 70, "Basic", 2)
        assert len(candidates) == 462  # (C(8,2)+C(8,3)+C(8,4))*3
        assert len(base["mix"]) == 1 and 2 <= len(best["mix"]) <= 4
        assert base["maintenance"] == best["maintenance"] == "Basic"
        assert len(ranking) == len(SPECIES)
        for result in [base, *candidates]:
            curve = result["curve"]
            assert len(curve) == len(YEARS)
            assert curve[0] == site["initial_cover_pct"]
            assert np.all((curve >= 0) & (curve <= 100))
            assert np.all(np.diff(curve) >= 0)
            hits = np.flatnonzero(curve >= 70)
            assert result["years_to_target"] == (int(hits[0]) if len(hits) else None)
        assert evaluate_scenarios(site, [(base["mix"], 800, "Basic")], models, 101)[0]["years_to_target"] is None
        try:
            optimize(bad, models, 70)
        except ValueError:
            pass
        else:
            raise AssertionError("Excluded land was not rejected")
    print("All integration tests passed.")

if __name__ == "__main__":
    main()
