"""Metadata and label definitions for the six released main models."""

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parent
MODEL_DIR = REPOSITORY_ROOT / "models"

# Label IDs in saved masks are one-based, matching the original analysis
# pipeline. Model channels are zero-based internally.
MODEL_CONFIGS = {
    "he_bg_cor_med": {
        "checkpoint": MODEL_DIR / "he_bg_cor_med.pth",
        "stain": "H&E",
        "task": "gross compartments",
        "microns_per_pixel": 2.0,
        "class_names": ("Background", "Medulla", "Cortex"),
        "colors": ((245, 245, 245), (65, 105, 225), (220, 20, 60)),
        "sha256": "7a65028d01dd503375f8e6f3db77a2cd644597c5a8a8fb6daf3e7d72950634ee",
    },
    "he_components": {
        "checkpoint": MODEL_DIR / "he_components.pth",
        "stain": "H&E",
        "task": "tissue components",
        "microns_per_pixel": 1.0,
        "class_names": (
            "NormalTubule",
            "Inflammation",
            "Glomerulus",
            "Artery",
            "Vein",
            "LymphaticVessel",
        ),
        "colors": (
            (238, 180, 80),
            (220, 20, 60),
            (65, 105, 225),
            (148, 0, 211),
            (0, 180, 180),
            (50, 205, 50),
        ),
        "sha256": "7a26cb2c1f15cfb08e974aef8de03096152f6c7d567ce451d2d729dd151654f8",
    },
    "pas_bg_cor_med": {
        "checkpoint": MODEL_DIR / "pas_bg_cor_med.pth",
        "stain": "PAS",
        "task": "gross compartments",
        "microns_per_pixel": 2.0,
        "class_names": ("Background", "Medulla", "Cortex"),
        "colors": ((245, 245, 245), (65, 105, 225), (220, 20, 60)),
        "sha256": "a92a11edc3fef0be4e97359201b8cfc0b699c3da5543dca1a77baed513f10b4e",
    },
    "pas_components": {
        "checkpoint": MODEL_DIR / "pas_components.pth",
        "stain": "PAS",
        "task": "tissue components",
        "microns_per_pixel": 1.0,
        "class_names": (
            "ProximalTubule",
            "DistalTubule",
            "TubularAtrophy",
            "AcuteInjury",
            "Glomerulus",
            "Artery",
            "Vein",
            "Fibrosis",
            "InflammatoryInfiltration",
        ),
        "colors": (
            (238, 180, 80),
            (255, 215, 0),
            (255, 140, 0),
            (255, 99, 71),
            (65, 105, 225),
            (148, 0, 211),
            (0, 180, 180),
            (70, 130, 180),
            (220, 20, 60),
        ),
        "sha256": "afc5b3a8aefd79bd88f9a2c86ecdfcc612b4c641d688fffa5f9bd58820f4c5ac",
    },
    "masson_bg_cor_med": {
        "checkpoint": MODEL_DIR / "masson_bg_cor_med.pth",
        "stain": "Masson",
        "task": "gross compartments",
        "microns_per_pixel": 2.0,
        "class_names": ("Background", "Medulla", "Cortex"),
        "colors": ((245, 245, 245), (65, 105, 225), (220, 20, 60)),
        "sha256": "71451975aa769ae89c5daac12b337ee6309c702b4ff58e7c47fb6632967f2717",
    },
    "masson_components": {
        "checkpoint": MODEL_DIR / "masson_components.pth",
        "stain": "Masson",
        "task": "tissue components",
        "microns_per_pixel": 1.0,
        "class_names": (
            "NormalTubule",
            "Glomerulus",
            "Artery",
            "Vein",
            "LymphaticVessel",
            "NonspecificFibrosis",
            "Fiber+",
            "Fiber++",
            "Fiber+++",
            "Fiber++++",
            "TubularAtrophy",
        ),
        "colors": (
            (238, 180, 80),
            (148, 0, 211),
            (220, 20, 60),
            (0, 180, 180),
            (50, 205, 50),
            (160, 160, 160),
            (173, 216, 230),
            (100, 149, 237),
            (30, 144, 255),
            (0, 0, 139),
            (255, 140, 0),
        ),
        "sha256": "f3947cd20b22c2c5f533655fb6b268288462e116e3ba72ef355fe185b2852ee2",
    },
}
