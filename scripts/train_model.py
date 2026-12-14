
"""Train and save the Job Matching AI model."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from job_matching.ml.training import train_matching_model
from job_matching.ml.artifacts import save_artifacts


def main():
    parser = argparse.ArgumentParser(
        description="Train Job Matching AI"
    )

    parser.add_argument(
        "--vacancies",
        required=True,
        help="Path to the vacancies CSV file",
    )

    parser.add_argument(
        "--profiles",
        default="data/samples/synthetic_resumes.json",
        help="Path to synthetic training profiles",
    )

    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory for trained model artifacts",
    )

    args = parser.parse_args()

    vacancies = pd.read_csv(args.vacancies)

    required = {"title", "description"}
    missing = required - set(vacancies.columns)

    if missing:
        raise ValueError(
            "Missing vacancy columns: "
            + ", ".join(sorted(missing))
        )

    valid_titles = vacancies["title"].notna() & (
        vacancies["title"]
        .astype(str)
        .str.strip()
        .ne("")
    )

    vacancies = vacancies.loc[
        valid_titles
    ].reset_index(drop=True)

    if len(vacancies) < 20:
        raise ValueError(
            "At least 20 vacancies are required"
        )

    with Path(args.profiles).open(
        "r", encoding="utf-8"
    ) as file:
        profiles = json.load(file)

    if not isinstance(profiles, list) or not profiles:
        raise ValueError(
            "Training profiles must contain a non-empty list"
        )

    print("Training Job Matching AI...")
    print(f"Vacancies: {len(vacancies)}")
    print(f"Training profiles: {len(profiles)}")

    result = train_matching_model(
        profiles,
        vacancies,
    )

    save_artifacts(
        result,
        args.model_dir,
    )

    print("\nTraining completed.")
    print(f"Training pairs: {result['train_count']}")
    print(f"Test pairs: {result['test_count']}")
    print("\nEvaluation on weak rule-based labels:")
    print(result["metrics"])

    print(
        f"\nArtifacts saved to: "
        f"{Path(args.model_dir).resolve()}"
    )


if __name__ == "__main__":
    main()
