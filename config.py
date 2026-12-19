"""Shared schema and demonstration assumptions (not ecological field guidance)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
SEED = 42
ELIGIBLE = "Degraded former forest"
LAND_TYPES = [
    ELIGIBLE, "Native grassland", "Wetland", "Existing forest",
    "Cropland", "Built-up", "Unknown",
]
SITE_FEATURES = [
    "rainfall_mm", "temperature_c", "soil_ph", "organic_carbon_pct",
    "clay_pct", "elevation_m", "slope_deg", "initial_cover_pct",
]
# Fictional numerical profiles for demonstrating the pipeline. They are
# deliberately NOT researched planting tolerances or verified native ranges.
# Each tuple: preferred rainfall, temperature, pH, clay, elevation.
SPECIES = {
    "Arjun": (1550, 26, 6.9, 29, 450),
    "Jamun": (1800, 24, 6.4, 32, 700),
    "Karanj": (1100, 28, 7.2, 25, 350),
    "Neem": (850, 29, 7.5, 20, 300),
    "Ain": (1700, 25, 6.5, 35, 600),
    "Behada": (1350, 26, 6.7, 29, 550),
    "Hirda": (2000, 23, 6.0, 37, 900),
    "Amla": (950, 27, 7.0, 23, 500),
}
SPECIES_FEATURES = SITE_FEATURES + ["species"]
RECOVERY_FEATURES = SITE_FEATURES + [
    "species_count", "mix_compatibility", "density_per_ha",
    "maintenance", "year",
]
DENSITIES = [400, 800, 1200]
MAINTENANCE_LEVELS = ["Basic", "Enhanced"]
YEARS = list(range(0, 31))
TARGET_DEFAULT = 70
