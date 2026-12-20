"""Read-only preflight shared by the Slurm launcher and the direct entry point."""
from pathlib import Path
import sys

import yaml


def checked_paths(config):
    job = Path.cwd().resolve(strict=True)
    repo = Path(__file__).resolve(strict=True).parents[1]
    values = yaml.safe_load(Path(config).read_text())
    inputs = {}
    for key in ("data_root", "reference", "map_dir"):
        path = Path(values[key]).resolve(strict=True)
        if not path.is_dir():
            raise ValueError(f"{key} must be a directory")
        inputs[key] = path
    for label, path in {"checkout": repo, **inputs}.items():
        if job.is_relative_to(path) or path.is_relative_to(job):
            raise ValueError(f"Run directory overlaps {label}")
    return inputs


if __name__ == "__main__":
    checked_paths(sys.argv[1])
