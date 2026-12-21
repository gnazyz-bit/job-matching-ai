import pandas as pd
import pytest

from job_matching.ml.features import FEATURES
from job_matching.ml.training import train_matching_model

from job_matching.ml.training import (
    split_vacancies,
)
from job_matching.ml.training import prepare_vacancy_ids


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


@pytest.fixture
def vacancies_with_duplicate_content():
    """Vacancies with repeated content but unique IDs."""

    rows = []

    for group_id in range(20):
        for copy_id in range(3):
            rows.append({
                "id": f"vacancy_{group_id}_{copy_id}",
                "title": f"Job title {group_id}",
                "description": f"Job description {group_id}",
                "location_restrictions": [
                    "Kazakhstan",
                    "Belgium",
                    "United States",
                ][copy_id],
            })

    return pd.DataFrame(rows)


def test_split_has_no_content_overlap(
    vacancies_with_duplicate_content,
):
    train, test = split_vacancies(
        vacancies_with_duplicate_content
    )

    train_content = set(
        zip(train["title"], train["description"])
    )

    test_content = set(
        zip(test["title"], test["description"])
    )

    assert train_content.isdisjoint(test_content)


def test_split_keeps_duplicate_groups_together(
    vacancies_with_duplicate_content,
):
    train, test = split_vacancies(
        vacancies_with_duplicate_content
    )

    combined = pd.concat(
        [
            train.assign(split="train"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )

    split_counts = combined.groupby(
        ["title", "description"]
    )["split"].nunique()

    assert (split_counts == 1).all()


def test_group_split_preserves_all_vacancies(
    vacancies_with_duplicate_content,
):
    train, test = split_vacancies(
        vacancies_with_duplicate_content
    )

    combined = pd.concat(
        [train, test],
        ignore_index=True,
    )

    assert len(combined) == len(
        vacancies_with_duplicate_content
    )

    assert sorted(combined["id"]) == sorted(
        vacancies_with_duplicate_content["id"]
    )


def test_group_split_is_reproducible(
    vacancies_with_duplicate_content,
):
    train1, test1 = split_vacancies(
        vacancies_with_duplicate_content,
        random_state=42,
    )

    train2, test2 = split_vacancies(
        vacancies_with_duplicate_content,
        random_state=42,
    )

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(test1, test2)


def test_group_split_respects_group_ratio(
    vacancies_with_duplicate_content,
):
    train, test = split_vacancies(
        vacancies_with_duplicate_content,
        test_size=0.2,
    )

    train_groups = train[
        ["title", "description"]
    ].drop_duplicates()

    test_groups = test[
        ["title", "description"]
    ].drop_duplicates()

    assert len(train_groups) == 16
    assert len(test_groups) == 4


def test_training_pairs_have_source_vacancy_id(
    trained_result,
):
    pairs = trained_result["training_pairs"]

    assert "source_vacancy_id" in pairs.columns


def test_source_vacancy_ids_do_not_overlap(
    trained_result,
):
    pairs = trained_result["training_pairs"]

    train_ids = set(
        pairs.loc[
            pairs["split"] == "train",
            "source_vacancy_id",
        ]
    )

    test_ids = set(
        pairs.loc[
            pairs["split"] == "test",
            "source_vacancy_id",
        ]
    )

    assert train_ids.isdisjoint(test_ids)


def test_source_vacancy_ids_preserve_all_vacancies(
    trained_result,
):
    pairs = trained_result["training_pairs"]

    assert pairs["source_vacancy_id"].nunique() == 100

    assert pairs["source_vacancy_id"].notna().all()


def test_source_vacancy_id_consistent_across_profiles(
    trained_result,
):
    pairs = trained_result["training_pairs"]

    counts = pairs.groupby(
        "source_vacancy_id"
    )["profile_id"].nunique()

    assert (counts == 2).all()


def test_training_preserves_original_vacancy_ids():
    profiles, vacancies = make_training_data()

    vacancies["id"] = [
        f"original_job_{i}"
        for i in range(len(vacancies))
    ]

    result = train_matching_model(
        profiles,
        vacancies,
    )

    pairs = result["training_pairs"]

    train_vacancies, test_vacancies = (
        split_vacancies(vacancies)
    )

    expected_ids = {
        "train": train_vacancies["id"].tolist(),
        "test": test_vacancies["id"].tolist(),
    }

    assert set(
        pairs["source_vacancy_id"]
    ) == set(vacancies["id"])

    for _, row in pairs.iterrows():
        expected_id = expected_ids[
            row["split"]
        ][int(row["vacancy_id"])]

        assert row["source_vacancy_id"] == expected_id


def test_source_vacancy_id_is_not_model_feature(
    trained_result,
):
    classifier = trained_result["classifier"]

    assert (
        "source_vacancy_id"
        not in classifier.feature_names_in_
    )

    assert "source_vacancy_id" not in FEATURES


def test_prepare_vacancy_ids_preserves_original_ids():
    vacancies = pd.DataFrame({
        "id": ["job_A", "job_B", "job_C"]
    })

    result = prepare_vacancy_ids(vacancies)

    assert result["source_vacancy_id"].tolist() == [
        "job_A", "job_B", "job_C"
    ]


def test_prepare_vacancy_ids_generates_missing_column():
    vacancies = pd.DataFrame({
        "title": ["Data Analyst", "Software Engineer"]
    })

    result = prepare_vacancy_ids(vacancies)

    assert result["source_vacancy_id"].tolist() == [
        "vacancy_0", "vacancy_1"
    ]


def test_prepare_vacancy_ids_rejects_missing_values():
    vacancies = pd.DataFrame({
        "id": ["job_A", None]
    })

    with pytest.raises(
        ValueError,
        match="Vacancy IDs must not be missing",
    ):
        prepare_vacancy_ids(vacancies)


def test_prepare_vacancy_ids_rejects_empty_values():
    vacancies = pd.DataFrame({
        "id": ["job_A", "   "]
    })

    with pytest.raises(
        ValueError,
        match="Vacancy IDs must not be empty",
    ):
        prepare_vacancy_ids(vacancies)


def test_prepare_vacancy_ids_rejects_duplicates():
    vacancies = pd.DataFrame({
        "id": ["job_A", "job_A"]
    })

    with pytest.raises(
        ValueError,
        match="Vacancy IDs must be unique",
    ):
        prepare_vacancy_ids(vacancies)


def test_prepare_vacancy_ids_does_not_modify_input():
    vacancies = pd.DataFrame({
        "id": ["job_A", "job_B"]
    })

    original = vacancies.copy(deep=True)

    prepare_vacancy_ids(vacancies)

    pd.testing.assert_frame_equal(
        vacancies,
        original,
    )
