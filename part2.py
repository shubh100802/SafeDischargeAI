from __future__ import annotations

import argparse
import sys

from src.learning.runner import run_part2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Part 2 learning layer for the discharge summary project")
    parser.add_argument(
        "--input",
        default="output/discharge_summary.json",
        help="Path to the Part 1 discharge_summary.json file.",
    )
    parser.add_argument(
        "--output_dir",
        default="output",
        help="Directory where learning artifacts will be written.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of evaluation runs to perform.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = run_part2(input_path=args.input, output_dir=args.output_dir, runs=args.runs)
    except Exception as exc:
        print(f"Part 2 failed: {exc}", file=sys.stderr)
        return 1
    print(f"Baseline score: {result['baseline_score']:.4f}")
    print(f"Post-learning score: {result['post_learning_score']:.4f}")
    print(f"Percentage improvement: {result['percentage_improvement']:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
