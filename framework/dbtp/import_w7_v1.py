# SPDX-License-Identifier: MIT
"""Compatibility entry point for a model pack's archived capture importer."""
import runpy

from .gpu.model import PACKS, alias_model


if __name__ == "__main__":
    name, _ = alias_model(__spec__.name)
    runpy.run_path(str(PACKS / f"{name}_archive.py"), run_name="__main__")
