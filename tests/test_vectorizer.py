
import joblib
import pandas as pd
import pytest

from job_matching.ml.features import (
    create_features,
    fit_title_vectorizer,
)


@pytest.fixture
def training_data():
    profiles = [
        {
            "target_position": "Data Analyst",
            "skills": ["Python", "SQL"],
            "experience_years": 3,
        }
    ]

    vacancies = pd.DataFrame(
        [
            {
                "title": "Data Analyst",
                "description": "Python and SQL",
            },
            {
                "title": "Data Engineer",
                "description": "Python and Spark",
            },
        ]
    )

    return profiles, vacancies


def test_vectorizer_is_fitted(training_data):
    profiles, vacancies = training_data

    vectorizer = fit_title_vectorizer(
        profiles, vacancies
    )

    assert "analyst" in vectorizer.vocabulary_
    assert "engineer" in vectorizer.vocabulary_


def test_vectorizer_does_not_learn_new_words(training_data):
    profiles, vacancies = training_data

    vectorizer = fit_title_vectorizer(
        profiles, vacancies
    )

    original_vocabulary = vectorizer.vocabulary_.copy()
    original_idf = vectorizer.idf_.copy()

    new_profiles = [
        {
            "target_position": "Quantum Physicist",
            "skills": [],
            "experience_years": 3,
        }
    ]

    create_features(
        new_profiles,
        vacancies,
        vectorizer=vectorizer,
    )

    assert vectorizer.vocabulary_ == original_vocabulary
    assert vectorizer.idf_ == pytest.approx(original_idf)
    assert "quantum" not in vectorizer.vocabulary_


def test_vectorizer_save_and_load(
    training_data, tmp_path
):
    profiles, vacancies = training_data

    vectorizer = fit_title_vectorizer(
        profiles, vacancies
    )

    before = create_features(
        profiles,
        vacancies,
        vectorizer=vectorizer,
    )

    path = tmp_path / "vectorizer.joblib"

    joblib.dump(vectorizer, path)
    loaded_vectorizer = joblib.load(path)

    after = create_features(
        profiles,
        vacancies,
        vectorizer=loaded_vectorizer,
    )

    pd.testing.assert_frame_equal(before, after)


def test_vectorizer_is_not_refitted(
    training_data, monkeypatch
):
    profiles, vacancies = training_data

    vectorizer = fit_title_vectorizer(
        profiles, vacancies
    )

    def unexpected_fit(*args, **kwargs):
        pytest.fail(
            "Vectorizer must not be refitted "
            "during feature creation"
        )

    monkeypatch.setattr(
        vectorizer, "fit", unexpected_fit
    )

    monkeypatch.setattr(
        vectorizer, "fit_transform", unexpected_fit
    )

    create_features(
        profiles,
        vacancies,
        vectorizer=vectorizer,
    )
