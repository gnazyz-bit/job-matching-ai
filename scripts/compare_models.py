
"""Compare baseline ranking and Logistic Regression on held-out cases."""

import sys
from pathlib import Path
from math import log2

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from job_matching.domain.models import Resume
from job_matching.ml.features import FEATURES, create_features
from job_matching.ml.training import split_vacancies
from job_matching.services.himalayas_matching_service import (
    match_himalayas_vacancies,
)


CASES = [
    {
        "profile": {
            "name": "Evaluation Candidate 1",
            "target_position": "Data Engineer",
            "experience_years": 5,
            "skills": [
                "Python", "SQL", "Spark",
                "AWS", "ETL", "Databricks",
            ],
            "country": None,
        },
        "labels": {
            24: 0,
            192: 0,
            134: 0,
            52: 1,
            59: 0,
            184: 1,
            150: 1,
            106: 0,
            28: 0,
            43: 0,
        },
    },
    {
        "profile": {
            "name": "Evaluation Candidate 2",
            "target_position": "Customer Service Representative",
            "experience_years": 3,
            "skills": [
                "Customer Service", "CRM",
                "Communication", "Zendesk",
                "English", "Spanish", "French",
            ],
            "country": None,
        },
        "labels": {
            8: 1,
            9: 2,
            49: 2,
            79: 0,
            165: 2,
            176: 1,
            58: 2,
            41: 1,
            116: 2,
            45: 0,
        },
    },
]


def ranking_metrics(labels, k=5):
    top = labels[:k]

    relevant = sum(label > 0 for label in labels)
    retrieved = sum(label > 0 for label in top)

    precision = retrieved / k
    recall = retrieved / relevant if relevant else 0.0

    def dcg(values):
        return sum(
            (2 ** label - 1) / log2(rank + 2)
            for rank, label in enumerate(values)
        )

    actual_dcg = dcg(top)
    ideal_dcg = dcg(sorted(labels, reverse=True)[:k])

    ndcg = actual_dcg / ideal_dcg if ideal_dcg else 0.0

    return {
        "Precision@5": precision,
        "Recall@5": recall,
        "NDCG@5": ndcg,
    }


def main():
    vacancies = pd.read_csv(
        ROOT / "data/processed/himalayas_vacancies.csv"
    )

    train, test = split_vacancies(vacancies)

    classifier = joblib.load(
        ROOT / "models/classifier.joblib"
    )

    vectorizer = joblib.load(
        ROOT / "models/vectorizer.joblib"
    )

    assert list(classifier.feature_names_in_) == FEATURES

    # Verify the held-out set against saved training pairs.
    pairs = pd.read_csv(ROOT / "models/training_pairs.csv")

    saved_train_ids = set(
        pairs.loc[
            pairs["split"] == "train",
            "source_vacancy_id",
        ]
    )

    saved_test_ids = set(
        pairs.loc[
            pairs["split"] == "test",
            "source_vacancy_id",
        ]
    )

    assert saved_train_ids == set(train["id"])
    assert saved_test_ids == set(test["id"])
    assert saved_train_ids.isdisjoint(saved_test_ids)

    results = []
    ranking_rows = []

    for case in CASES:
        profile = case["profile"]
        labels = case["labels"]

        resume = Resume.model_validate(profile)

        pool = test.iloc[list(labels)].copy()

        pool["relevance"] = [
            labels[index] for index in pool.index
        ]

        pool = pool.reset_index(drop=True)

        assert set(pool["id"]).isdisjoint(saved_train_ids)

        # Baseline with existing eligibility filtering.
        baseline = match_himalayas_vacancies(
            resume,
            pool.copy(),
        )

        if len(baseline) != len(pool):
            raise ValueError(
                "Evaluation pool contains excluded vacancies."
            )

        assert set(baseline["id"]) == set(pool["id"])

        baseline = baseline.sort_values(
            ["match_score", "id"],
            ascending=[False, True],
        ).reset_index(drop=True)

        # Logistic Regression using the saved TF-IDF.
        features = create_features(
            [profile],
            pool,
            vectorizer=vectorizer,
        )

        positive_index = list(
            classifier.classes_
        ).index(1)

        probabilities = classifier.predict_proba(
            features[FEATURES]
        )[:, positive_index]

        ml = pool.copy()
        ml["match_score"] = probabilities

        ml = ml.sort_values(
            ["match_score", "id"],
            ascending=[False, True],
        ).reset_index(drop=True)

        for method, ranked in [
            ("Baseline", baseline),
            ("Logistic Regression", ml),
        ]:
            metrics = ranking_metrics(
                ranked["relevance"].tolist()
            )

            results.append({
                "Candidate": profile["target_position"],
                "Method": method,
                **metrics,
            })

            print("\n" + "=" * 65)
            print(profile["target_position"], "|", method)
            print(
                ranked[
                    ["title", "match_score", "relevance"]
                ].head(5).to_string(index=False)
            )

            for rank, row in ranked.iterrows():
                ranking_rows.append({
                    "candidate": profile["target_position"],
                    "method": method,
                    "rank": rank + 1,
                    "source_vacancy_id": row["id"],
                    "title": row["title"],
                    "score": row["match_score"],
                    "relevance": row["relevance"],
                })

    summary = pd.DataFrame(results)

    averages = summary.groupby("Method")[
        ["Precision@5", "Recall@5", "NDCG@5"]
    ].mean()

    print("\n" + "=" * 65)
    print("RESULTS BY CANDIDATE")
    print(summary.round(4).to_string(index=False))

    print("\nAVERAGE RESULTS")
    print(averages.round(4).to_string())

    output = ROOT / "data/evaluation"
    output.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        output / "comparison_results.csv",
        index=False,
    )

    averages.to_csv(
        output / "comparison_summary.csv"
    )

    pd.DataFrame(ranking_rows).to_csv(
        output / "comparison_rankings.csv",
        index=False,
    )

    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
