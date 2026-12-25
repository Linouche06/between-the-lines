"""Run from the repository root after downloading the data."""
import argparse
from pathlib import Path

import yaml

from src.training import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--demo-only", action="store_true")
    args = parser.parse_args()
    run(yaml.safe_load(Path(args.config).read_text()), args.demo_only)
