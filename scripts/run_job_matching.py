
"""Run Job Matching AI using previously trained artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from job_matching.services.job_matching_pipeline import (
    run_pipeline,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run Job Matching AI using a trained model"
        )
    )

    parser.add_argument(
        "--resume",
        default="data/samples/resume_data_analyst.json",
    )

    parser.add_argument(
        "--vacancies",
        default="data/processed/himalayas_vacancies.csv",
    )

    parser.add_argument(
        "--output",
        default="data/processed/job_matching_results",
    )

    parser.add_argument(
        "--chosen-rank",
        type=int,
        default=1,
        help="Vacancy rank (1-5) for letter",
    )

    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory with trained model artifacts",
    )

    args = parser.parse_args()

    result = run_pipeline(
        resume_path=args.resume,
        vacancies_path=args.vacancies,
        output_dir=args.output,
        chosen_rank=args.chosen_rank,
        model_dir=args.model_dir,
    )

    print(result["report"])

    print(
        f"Previous training examples: "
        f"{result['training_count']}; "
        f"evaluation examples: "
        f"{result['test_count']}"
    )

    print(
        f"Ranked matching vacancies: "
        f"{result['ranked_count']}; "
        f"output: {args.output}"
    )


if __name__ == "__main__":
    main()
