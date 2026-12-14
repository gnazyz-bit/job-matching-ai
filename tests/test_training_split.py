import pandas as pd
import pytest

from job_matching.ml.features import FEATURES
from job_matching.ml.training import train_matching_model

from job_matching.ml.training import (
    split_vacancies,
)


def make_vacancies():
    return pd.DataFrame(
        {
            "title": [
                f"Vacancy {i}" for i in range(100)
            ],
            "description": [
                "Python and SQL"
            ] * 100,
            "original_id": list(range(100)),
        }
    )


def test_training_split_ratio():
    vacancies = make_vacancies()

    train, test = split_vacancies(vacancies)

    assert len(train) == 80
    assert len(test) == 20


def test_training_split_no_overlap():
    vacancies = make_vacancies()

    train, test = split_vacancies(vacancies)

    train_ids = set(train["original_id"])
    test_ids = set(test["original_id"])

    assert train_ids.isdisjoint(test_ids)


def test_training_split_preserves_all_vacancies():
    vacancies = make_vacancies()

    train, test = split_vacancies(vacancies)

    combined_ids = (
        set(train["original_id"])
        | set(test["original_id"])
    )

    assert combined_ids == set(
        vacancies["original_id"]
    )


def test_training_split_is_reproducible():
    vacancies = make_vacancies()

    train1, test1 = split_vacancies(vacancies)
    train2, test2 = split_vacancies(vacancies)

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(test1, test2)


def make_training_data():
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
                    f"Data Analyst uniqueword{i}"
                    if i % 2 == 0
                    else f"Software Engineer uniqueword{i}"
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
def trained_result():
    profiles, vacancies = make_training_data()

    return train_matching_model(
        profiles,
        vacancies,
    )


def test_model_training_returns_artifacts(
    trained_result,
):
    assert "classifier" in trained_result
    assert "vectorizer" in trained_result
    assert "metrics" in trained_result

    assert hasattr(
        trained_result["classifier"],
        "coef_",
    )

    assert hasattr(
        trained_result["vectorizer"],
        "vocabulary_",
    )


def test_training_pair_counts(trained_result):
    assert trained_result["train_count"] == 160
    assert trained_result["test_count"] == 40

    assert len(
        trained_result["training_pairs"]
    ) == 200


def test_training_uses_all_expected_features(
    trained_result,
):
    classifier = trained_result["classifier"]

    assert list(
        classifier.feature_names_in_
    ) == FEATURES


def test_no_test_vocabulary_leakage(
    trained_result,
):
    _, vacancies = make_training_data()

    _, test_vacancies = split_vacancies(
        vacancies
    )

    vocabulary = trained_result[
        "vectorizer"
    ].vocabulary_

    for title in test_vacancies["title"]:
        unique_word = title.split()[-1].lower()

        assert unique_word not in vocabulary


def test_training_pairs_have_split_information(
    trained_result,
):
    pairs = trained_result["training_pairs"]

    assert set(pairs["split"]) == {
        "train",
        "test",
    }

    assert (pairs["split"] == "train").sum() == 160
    assert (pairs["split"] == "test").sum() == 40
