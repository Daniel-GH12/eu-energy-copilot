"""CLI runner executing the 28-case golden dataset evaluation and saving JSON + Markdown reports."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from eu_energy_copilot.bootstrap import build_runtime_components
from eu_energy_copilot.config import get_settings
from eu_energy_copilot.evaluation.runner import DeterministicEvalLLM, EvaluationRunner
from eu_energy_copilot.llm.base import LLMProvider


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run automated evaluation over eval/golden_dataset.json.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/golden_dataset.json"),
        help="Path to golden dataset JSON.",
    )
    parser.add_argument(
        "--mode",
        choices=("deterministic", "live"),
        default="deterministic",
        help="Use zero-cost deterministic CI harness or live configured LLMProvider (Ollama/Cloud).",
    )
    parser.add_argument(
        "--use-llm-judge",
        action="store_true",
        help="Enable RAGAS-style LLM-as-a-judge scoring using the configured live LLM provider.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eval/reports"),
        help="Directory where latest_report.json and latest_report.md are written.",
    )
    return parser.parse_args()


async def _run_async(args: argparse.Namespace) -> None:
    settings = get_settings()
    components = build_runtime_components(
        settings,
        auto_bootstrap=True,
        require_llm=(args.mode == "live" or args.use_llm_judge),
    )
    try:
        llm: LLMProvider = components.llm if args.mode == "live" else DeterministicEvalLLM()
        judge_llm: LLMProvider | None = components.llm if args.use_llm_judge else None

        runner = EvaluationRunner(
            settings=settings,
            llm=llm,
            retriever=components.retriever,
            duckdb_client=components.duckdb_client,
            judge_llm=judge_llm,
            evaluation_mode=args.mode,
        )
        report = await runner.run(args.dataset)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_out = args.output_dir / "latest_report.json"
        md_out = args.output_dir / "latest_report.md"
        json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_text = EvaluationRunner.render_markdown_report(report)
        md_out.write_text(md_text, encoding="utf-8")

        print(md_text)
        print(f"Saved JSON report to: {json_out}")
        print(f"Saved Markdown report to: {md_out}")
    finally:
        components.close()


def main() -> None:
    args = parse_args()
    asyncio.run(_run_async(args))


if __name__ == "__main__":
    main()
