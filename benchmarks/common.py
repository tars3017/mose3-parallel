"""Shared pieces of the benchmark: the suite (clips.json).

The scripts run from the repository root (`python benchmarks/<script>.py`, or under torchrun) with the package
installed (`pip install -e .`). Video paths in clips.json are relative to the repository root.
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).with_name("clips.json")
PROFILES = tuple(json.loads(CONFIG_PATH.read_text())["profiles"])


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Shows a script's docstring as written and every option's default."""


def load_config(profile):
    """Returns the settings and one profile of clips.json as one dict."""
    config = json.loads(CONFIG_PATH.read_text())
    return {"version": config["version"], "profile": profile, "settings": config["settings"],
            **config["profiles"][profile]}
