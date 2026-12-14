
import pandas as pd
import pytest

from job_matching.ml.features import (
    create_features,
    fit_title_vectorizer,
)
from job_matching.matching.skills_matching import (
    extract_skills,
    calculate_skill_overlap,
)
from job_matching.domain.models import Resume
from job_matching.services.himalayas_matching_service import (
    match_himalayas_vacancies,
)

@pytest.mark.parametrize(
    "skills, expected",
    [
        (["Python", "SQL", "Excel"], 1.0),
        (["Python", "SQL", "Excel", "Docker", "Git"], 1.0),
        (["Python", "SQL"], 2 / 3),
        (["Python"], 1 / 3),
        (["Docker", "Git"], 0.0),
        ([], 0.0),
    ],
)
def test_skill_overlap(skills, expected):
    profiles = [
        {
            "target_position": "Data Analyst",
            "skills": skills,
            "experience_years": 3,
        }
    ]

    vacancies = pd.DataFrame(
        [
            {
                "title": "Data Analyst",
                "description": "Required skills: Python, SQL, Excel.",
            }
        ]
    )

    vectorizer = fit_title_vectorizer(
        profiles,
        vacancies,
    )

    features = create_features(
        profiles,
        vacancies,
        vectorizer=vectorizer,
    )

    assert features.iloc[0]["skill_overlap"] == pytest.approx(expected)
    
@pytest.mark.parametrize(
    "description, expected",
    [
        (
            "Required: Python, SQL, Excel.",
            {"Python", "SQL", "Excel"},
        ),
        (
            "Experience with Docker and Kubernetes.",
            {"Docker", "Kubernetes"},
        ),
        (
            "Knowledge of Agile, Scrum and Jira.",
            {"Agile", "Scrum", "Jira"},
        ),
        (
            "Experience with Figma and Prototyping.",
            {"Figma", "Prototyping"},
        ),
        (
            "Experience with SEO and Marketing.",
            {"SEO", "Marketing"},
        ),
        (
            "Motivated and responsible employee.",
            set(),
        ),
    ],
)
def test_extract_skills(description, expected):
    assert set(extract_skills(description)) == expected


def test_skill_overlap_no_detected_skills():
    assert calculate_skill_overlap(
        ["Python", "SQL"], []
    ) == 0.0


def test_skill_overlap_case_insensitive():
    assert calculate_skill_overlap(
        ["python", "SQL"], ["Python", "sql"]
    ) == 1.0


def test_skill_overlap_duplicate_skills():
    assert calculate_skill_overlap(
        ["Python", "Python", "SQL"],
        ["Python", "SQL", "Excel"],
    ) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "skills, expected",
    [
        (["Docker", "Kubernetes", "Git"], 1.0),
        (["Docker", "Kubernetes", "Git", "Python"], 1.0),
        (["Docker", "Git"], 2 / 3),
        (["Docker"], 1 / 3),
        (["Excel"], 0.0),
        ([], 0.0),
    ],
)
def test_baseline_and_ml_skill_consistency(skills, expected):
    resume = Resume(
        target_position="Software Engineer",
        skills=skills,
        experience_years=3,
    )

    vacancies = pd.DataFrame(
        [
            {
                "title": "Software Engineer",
                "description": (
                    "Required skills: Docker, Kubernetes, Git."
                ),
                "seniority": "mid-level",
            }
        ]
    )

    baseline = match_himalayas_vacancies(
        resume, vacancies
    )

    profiles = [resume.model_dump()]

    vectorizer = fit_title_vectorizer(
        profiles,
        vacancies,
    )

    ml_features = create_features(
        profiles,
        vacancies,
        vectorizer=vectorizer,
    )

    baseline_score = baseline.iloc[0]["skill_score"]
    ml_score = ml_features.iloc[0]["skill_overlap"]

    assert baseline_score == pytest.approx(
        expected, abs=0.0001
    )
    assert ml_score == pytest.approx(expected)
