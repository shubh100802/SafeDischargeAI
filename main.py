from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.agent.discharge_agent import DischargeSummaryAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic AI Discharge Summary Generator")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--pdf",
        help="Path to a single patient PDF file.",
    )
    input_group.add_argument(
        "--patient_folder",
        help="Path to a folder containing patient PDF documents.",
    )
    parser.add_argument(
        "--output_dir",
        default="output",
        help="Directory where generated outputs will be saved.",
    )
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=10,
        help="Maximum number of agent loop iterations.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable persistent page-text caching to reuse local extraction and OCR results across runs.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Bypass saved page-text cache entries and rebuild them during this run.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print page-level extraction details and Gemini API usage during ingestion.",
    )
    return parser.parse_args()


def resolve_input_path(args: argparse.Namespace) -> str:
    raw_input = args.pdf or args.patient_folder
    if not raw_input:
        raise ValueError("Provide either --pdf <file.pdf> or --patient_folder <folder>.")

    input_path = Path(raw_input).expanduser()
    if not input_path.exists():
        raise ValueError(
            f"Input path not found: {raw_input}. Provide an existing PDF file or folder."
        )

    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(
                f"Expected a PDF file, but got: {raw_input}. Use a .pdf file or a folder containing PDFs."
            )
        return str(input_path)

    if input_path.is_dir():
        pdf_count = len(list(input_path.glob("*.pdf")))
        if pdf_count == 0:
            raise ValueError(
                f"No PDF files were found in folder: {raw_input}. Add at least one .pdf file and try again."
            )
        return str(input_path)

    raise ValueError(
        f"Unsupported input path: {raw_input}. Provide either a PDF file or a folder containing PDFs."
    )


def main() -> int:
    try:
        args = parse_args()
        input_path = resolve_input_path(args)
    except ValueError as exc:
        print(f"Input validation error: {exc}", file=sys.stderr)
        return 2

    agent = DischargeSummaryAgent(
        patient_folder=input_path,
        max_iterations=args.max_iterations,
        use_cache=args.cache,
        refresh_cache=args.refresh_cache,
        debug=args.debug,
    )
    agent.run()
    agent.save_outputs(args.output_dir)
    print(f"Total Gemini requests: {agent.gemini_client.request_count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
