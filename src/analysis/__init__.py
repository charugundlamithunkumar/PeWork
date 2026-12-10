"""Label audit, rating-family ablation, and sensitivity analysis modules."""

from pathlib import Path


def default_package():
    for parent in Path(__file__).resolve().parents:
        if (parent / "models" / "baseline" / "model.json").is_file():
            return parent
    return Path(".")
