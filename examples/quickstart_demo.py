"""Quickstart demonstration of wearscreen on synthetic longitudinal smartwatch data."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from wearscreen.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["demo"]))
