"""Run this benchmark from the repository root or its own directory."""

import sys
from pathlib import Path

from configs.defaults import DEFAULTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bayes_pfcl.training import main


if __name__ == "__main__":
    main(defaults=DEFAULTS)
