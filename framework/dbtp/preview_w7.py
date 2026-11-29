# SPDX-License-Identifier: MIT
"""Deprecated alias for importing a saved Metal capture."""
import argparse
from pathlib import Path

from .gpu.model import alias_model
from .metal import import_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("capture", "replay", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    _, workload = alias_model(__spec__.name)
    import_capture(workload, **vars(args))


if __name__ == "__main__":
    main()
