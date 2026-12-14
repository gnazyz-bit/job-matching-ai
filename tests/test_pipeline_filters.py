
import json

import pandas as pd
import pytest

from job_matching.ml.training import train_matching_model
from job_matching.ml.artifacts import save_artifacts
from job_matching.services.job_matching_pipeline import (
    run_pipeline,
)


@pytest.fixture
def prepared_model(tmp_path):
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
            }
            for i in range(100)
        ]
    )

    model_dir = tmp_path / "models"

    result = train_matching_model(
        profiles,
        vacancies,
    )

    save_artifacts(result, model_dir)

    return model_dir


@pytest.fixture
def resume_path(tmp_path):
    resume = {
        "name": "Test Candidate",
        "target_position": "Data Analyst",
        "country": "Kazakhstan",
        "skills": ["Python", "SQL", "Excel"],
        "experience_years": 3,
    }

    path = tmp_path / "resume.json"

    path.write_text(
        json.dumps(resume),
        encoding="utf-8",
    )

    return path


@pytest.fixture
def test_vacancies():
    now = pd.Timestamp.now(tz="UTC").timestamp()

    rows = [
        (
            "available",
            "['Kazakhstan']",
            now + 86400,
        ),
        (
            "wrong_country",
            "['United States']",
            now + 86400,
        ),
        (
            "expired",
            "['Kazakhstan']",
            now - 86400,
        ),
        (
            "unknown_location",
            "[]",
            now + 86400,
        ),
        (
            "unknown_expiration",
            "['Kazakhstan']",
            None,
        ),
    ]

    return pd.DataFrame(
        [
            {
                "id": vacancy_id,
                "title": "Data Analyst",
                "description": "Python SQL Excel",
                "seniority": "mid-level",
                "company": "Test Company",
                "url": (
                    f"https://example.com/{vacancy_id}"
                ),
                "location_restrictions": location,
                "expires_at": expiration,
            }
            for vacancy_id, location, expiration in rows
        ]
    )


@pytest.fixture
def pipeline_result(
    tmp_path,
    prepared_model,
    resume_path,
    test_vacancies,
):
    vacancies_path = tmp_path / "vacancies.csv"

    test_vacancies.to_csv(
        vacancies_path,
        index=False,
    )

    output_dir = tmp_path / "results"

    result = run_pipeline(
        resume_path=resume_path,
        vacancies_path=vacancies_path,
        output_dir=output_dir,
        model_dir=prepared_model,
    )

    ranked = pd.read_csv(
        output_dir / "ranked_vacancies.csv"
    )

    return result, ranked


def test_ml_excludes_wrong_country(pipeline_result):
    _, ranked = pipeline_result

    assert "wrong_country" not in ranked["id"].tolist()


def test_ml_excludes_expired_vacancies(pipeline_result):
    _, ranked = pipeline_result

    assert "expired" not in ranked["id"].tolist()


def test_ml_keeps_available_vacancies(pipeline_result):
    result, ranked = pipeline_result

    assert "available" in ranked["id"].tolist()
    assert result["ranked_count"] == 3


def test_ml_reports_unknown_statuses(pipeline_result):
    result, ranked = pipeline_result

    assert "unknown_location" in ranked["id"].tolist()
    assert "unknown_expiration" in ranked["id"].tolist()

    assert (
        "WARNING: Geographical eligibility is not confirmed."
        in result["report"]
    )

    assert (
        "WARNING: Vacancy expiration is not confirmed."
        in result["report"]
    )


def test_ml_preserves_filter_statistics(pipeline_result):
    result, ranked = pipeline_result

    stats = result["filter_stats"]

    assert stats["total"] == 5
    assert stats["excluded"] == 2
    assert stats["remaining"] == 3
    assert stats["expired"] == 1
    assert stats["location_ineligible"] == 1

    assert "location_status" in ranked.columns
    assert "expiration_status" in ranked.columns

    statuses = ranked.set_index("id")

    assert (
        statuses.loc["available", "location_status"]
        == "eligible"
    )

    assert (
        statuses.loc["unknown_location", "location_status"]
        == "unknown"
    )

    assert (
        statuses.loc["unknown_expiration", "expiration_status"]
        == "unknown"
    )


def test_ml_skips_scoring_when_all_excluded(
    tmp_path,
    prepared_model,
    resume_path,
    test_vacancies,
    monkeypatch,
):
    vacancies = test_vacancies[
        test_vacancies["id"].isin(
            ["wrong_country", "expired"]
        )
    ]

    vacancies_path = tmp_path / "excluded.csv"

    vacancies.to_csv(
        vacancies_path,
        index=False,
    )

    def unexpected_scoring(*args, **kwargs):
        pytest.fail(
            "ML scoring must not run "
            "when all vacancies are excluded"
        )

    monkeypatch.setattr(
        "job_matching.services.job_matching_pipeline.score_candidates",
        unexpected_scoring,
    )

    output_dir = tmp_path / "empty_results"

    result = run_pipeline(
        resume_path=resume_path,
        vacancies_path=vacancies_path,
        output_dir=output_dir,
        model_dir=prepared_model,
    )

    assert result["ranked_count"] == 0
    assert result["filter_stats"]["remaining"] == 0

    assert (
        "No vacancies remained after eligibility filtering."
        in result["report"]
    )

    ranked = pd.read_csv(
        output_dir / "ranked_vacancies.csv"
    )

    assert ranked.empty
    assert "location_status" in ranked.columns
    assert "expiration_status" in ranked.columns
