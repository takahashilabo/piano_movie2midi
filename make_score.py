"""
Convert piano.mid (output of split_hands.py) to a piano score PDF via MuseScore 4.

Usage:
    uv run python make_score.py
    uv run python make_score.py --input piano.mid --out piano.pdf
"""

import argparse
import os
from pathlib import Path

from fix_mscz import fix_and_export


def main():
    parser = argparse.ArgumentParser(
        description="Convert piano.mid to piano score PDF via MuseScore 4")
    parser.add_argument("--input",     default="piano.mid")
    parser.add_argument("--out",       default="piano.pdf")
    parser.add_argument("--max-beats", type=float, default=1.0,
                        help="Max note duration in beats (default: 1.0 = quarter note). "
                             "Try 0.5 for eighth notes.")
    args = parser.parse_args()

    if not Path(args.input).exists():
        raise FileNotFoundError(
            f"{args.input} not found. Run split_hands.py first.")

    print("=== Piano Score Generator ===")
    fix_and_export(args.input, args.out, max_note_beats=args.max_beats)
    print(f"\nDone! → {args.out}")


if __name__ == "__main__":
    main()
