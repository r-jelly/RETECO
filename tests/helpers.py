"""Shared paths and skip decorators for the test suite."""
import os
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "reteco_data"
KIT = REPO / "RETECO" / "starter_kit"
OFFICIAL_RUNS = REPO / "RETECO" / "baselines_official"

needs_data = unittest.skipUnless((DATA / "track1_tempo").is_dir(), "reteco_data not found")
needs_kit = unittest.skipUnless((KIT / "official_baseline.py").is_file(), "RETECO starter kit not found")
slow = unittest.skipUnless(os.environ.get("RETECO_SLOW") == "1", "set RETECO_SLOW=1 to run slow tests")


def import_kit(name):
    """Import a starter-kit module (official reference code) by name."""
    import importlib
    import sys
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    return importlib.import_module(name)
