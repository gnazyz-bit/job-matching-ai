
import json

import pandas as pd
import pytest

from job_matching.ml.artifacts import (
    save_artifacts,
    load_artifacts,
)
from job_matching.ml.features import (
    FEATURES,
    create_features,
)
from job_matching.ml.training import (
    train_matching_model,
)


@pytest.fixture
def training_data():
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

    return profiles, vacancies


@pytest.fixture
def trained_result(training_data):
    profiles, vacancies = training_data

    return train_matching_model(
        profiles,
        vacancies,
    )


def test_save_artifacts(
    trained_result, tmp_path
):
    save_artifacts(trained_result, tmp_path)

    expected_files = [
        "classifier.joblib",
        "vectorizer.joblib",
        "metadata.json",
        "training_pairs.csv",
        "evaluation.txt",
    ]

    for name in expected_files:
        assert (tmp_path / name).is_file()


def test_load_artifacts(
    trained_result, tmp_path
):
    save_artifacts(trained_result, tmp_path)

    classifier, vectorizer, metadata = (
        load_artifacts(tmp_path)
    )

    assert hasattr(classifier, "coef_")
    assert hasattr(vectorizer, "vocabulary_")
    assert metadata["features"] == FEATURES


def test_predictions_are_preserved(
    trained_result,
    training_data,
    tmp_path,
):
    profiles, vacancies = training_data

    original_model = trained_result["classifier"]
    original_vectorizer = trained_result["vectorizer"]

    before_features = create_features(
        profiles,
        vacancies,
        vectorizer=original_vectorizer,
    )

    before = original_model.predict_proba(
        before_features[FEATURES]
    )

    save_artifacts(trained_result, tmp_path)

    model, vectorizer, _ = load_artifacts(
        tmp_path
    )

    after_features = create_features(
        profiles,
        vacancies,
        vectorizer=vectorizer,
    )

    after = model.predict_proba(
        after_features[FEATURES]
    )

    assert before == pytest.approx(after)


def test_missing_artifacts(tmp_path):
    with pytest.raises(
        FileNotFoundError,
        match="Train the model first",
    ):
        load_artifacts(tmp_path)


def test_incompatible_feature_schema(
    trained_result, tmp_path
):
    save_artifacts(trained_result, tmp_path)

    path = tmp_path / "metadata.json"

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata["features"] = ["wrong_feature"]

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="feature schema",
    ):
        load_artifacts(tmp_path)
