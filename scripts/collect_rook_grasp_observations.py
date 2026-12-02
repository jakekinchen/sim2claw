"""Collect all frozen development rook resets on the local historical simulator."""

import argparse
from pathlib import Path

from sim2claw.rook_observations import collect_development

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="New local dataset directory"
    )
    collect_development(parser.parse_args().output)
