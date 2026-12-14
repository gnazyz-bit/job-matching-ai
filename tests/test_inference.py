
import json

import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

from job_matching.ml.training import train_matching_model
from job_matching.ml.artifacts import save_artifacts
from job_matching.services.job_matching_pipeline import (
    run_pipeline,
)


def test_inference_does_not_retrain(tmp_path, monkeypatch):
    profiles = [
        {
            "target_position": "Data Analyst",
            "skills": ["Python", "SQL", "Excel"],
            "experience_years": 3,
        },
        {
            "target_position": "Software Engineer",
            "skills": ["Java", "Docker", "Git"],
            "experience_years": 5,
        },
    ]

    vacancies = pd.DataFrame(
        [
            {
                "title": (
                    "Data Analyst"
                    if i % 2 == 0
                    else "Software Engineer"
                ),
                "description": (
                    "Python SQL Excel"
                    if i % 2 == 0
                    else "Java Docker Git"
                ),
                "seniority": "mid-level",
                "company": "Test Company",
                "url": f"https://example.com/jobs/{i}",
            }
            for i in range(100)
        ]
    )

    model_dir = tmp_path / "models"

    # Training is allowed before inference.
    result = train_matching_model(profiles, vacancies)
    save_artifacts(result, model_dir)

    vacancies_path = tmp_path / "vacancies.csv"
    vacancies.to_csv(vacancies_path, index=False)

    resume_path = tmp_path / "resume.json"
    resume_path.write_text(
        json.dumps(profiles[0]),
        encoding="utf-8",
    )

    # Save artifact contents before inference.
    model_before = (
        model_dir / "classifier.joblib"
    ).read_bytes()

    vectorizer_before = (
        model_dir / "vectorizer.joblib"
    ).read_bytes()

    def unexpected_fit(*args, **kwargs):
        pytest.fail(
            "Training must not occur during inference"
        )

    # Prohibit training during inference.
    monkeypatch.setattr(
        LogisticRegression, "fit", unexpected_fit
    )

    monkeypatch.setattr(
        TfidfVectorizer, "fit", unexpected_fit
    )

    monkeypatch.setattr(
        TfidfVectorizer, "fit_transform", unexpected_fit
    )

    output_dir = tmp_path / "results"

    result = run_pipeline(
        resume_path=resume_path,
        vacancies_path=vacancies_path,
        output_dir=output_dir,
        model_dir=model_dir,
    )

    assert result["ranked_count"] > 0

    assert (
        output_dir / "ranked_vacancies.csv"
    ).is_file()

    assert (
        output_dir / "recommendations_and_letter.txt"
    ).is_file()

    assert not (
        output_dir / "classifier.joblib"
    ).exists()

    assert not (
        output_dir / "training_pairs.csv"
    ).exists()

    # Confirm that saved artifacts were not modified.
    assert (
        model_dir / "classifier.joblib"
    ).read_bytes() == model_before

    assert (
        model_dir / "vectorizer.joblib"
    ).read_bytes() == vectorizer_before
