from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupShuffleSplit

from job_matching.ml.features import (
    FEATURES,
    create_features,
    fit_title_vectorizer,
)


def prepare_vacancy_ids(
    vacancies: pd.DataFrame,
) -> pd.DataFrame:
    """Preserve original vacancy IDs before splitting."""

    vacancies = vacancies.copy()

    if "id" in vacancies.columns:
        ids = vacancies["id"]

        if ids.isna().any():
            raise ValueError(
                "Vacancy IDs must not be missing"
            )

        if ids.astype(str).str.strip().eq("").any():
            raise ValueError(
                "Vacancy IDs must not be empty"
            )

        if ids.duplicated().any():
            raise ValueError(
                "Vacancy IDs must be unique"
            )

        vacancies["source_vacancy_id"] = ids

    else:
        vacancies["source_vacancy_id"] = [
            f"vacancy_{i}"
            for i in range(len(vacancies))
        ]

    return vacancies

def split_vacancies(
    vacancies: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split vacancies by content groups before fitting
    the vectorizer to prevent duplicate-content leakage.
    """

    # 1. Group vacancies with identical content.
    groups = vacancies.groupby(
        ["title", "description"],
        sort=False,
        dropna=False,
    ).ngroup()

    # 2. Create a reproducible group-based splitter.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    # 3. Split groups into training and test sets.
    train_indices, test_indices = next(
        splitter.split(
            vacancies,
            groups=groups,
        )
    )

    # 4. Select vacancies using positional indices.
    train = vacancies.iloc[train_indices]
    test = vacancies.iloc[test_indices]

    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def make_weak_labels(rows):
    """Transparent synthetic examples, intentionally NOT human ground truth."""
    role = rows["role_overlap"] >= 0.5
    text = rows["title_similarity"] >= 0.27
    skills = rows["skill_overlap"] >= 0.20
    exp = rows["experience_fit"] >= 0.38
    # Role gate prevents arbitrary shared 'analyst' words from determining a match.
    return ((role & (text | skills) & exp)).astype(int)

def train_matching_model(
    profiles,
    vacancies: pd.DataFrame,
):
    """Train a classifier and TF-IDF vectorizer
    without fitting on held-out vacancies.
    """

        # 1. Preserve original IDs before splitting.
    vacancies = prepare_vacancy_ids(vacancies)

    # 2. Split vacancies before feature extraction.
    train_vacancies, test_vacancies = split_vacancies(
        vacancies
    )

    # 2. Fit TF-IDF using training data only.
    vectorizer = fit_title_vectorizer(
        profiles,
        train_vacancies,
    )

    # 3. Create features using the same vectorizer.
    train = create_features(
        profiles,
        train_vacancies,
        vectorizer=vectorizer,
    )

    test = create_features(
        profiles,
        test_vacancies,
        vectorizer=vectorizer,
    )

    # Attach original vacancy IDs to feature rows.
    train["source_vacancy_id"] = train["vacancy_id"].map(
        train_vacancies["source_vacancy_id"]
    )

    test["source_vacancy_id"] = test["vacancy_id"].map(
        test_vacancies["source_vacancy_id"]
    )

    # 4. Generate weak labels.
    train["label"] = make_weak_labels(train)
    test["label"] = make_weak_labels(test)

    if train["label"].nunique() < 2:
        raise ValueError(
            "Training data must contain both classes"
        )

    if test["label"].nunique() < 2:
        raise ValueError(
            "Test data must contain both classes"
        )

    # 5. Train Logistic Regression.
    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )

    classifier.fit(
        train[FEATURES],
        train["label"],
    )

    # 6. Evaluate on held-out vacancies.
    predictions = classifier.predict(
        test[FEATURES]
    )

    metrics = classification_report(
        test["label"],
        predictions,
        zero_division=0,
    )

    # 7. Preserve split information.
    train["split"] = "train"
    test["split"] = "test"

    training_pairs = pd.concat(
        [train, test],
        ignore_index=True,
    )

    return {
        "classifier": classifier,
        "vectorizer": vectorizer,
        "metrics": metrics,
        "training_pairs": training_pairs,
        "train_count": len(train),
        "test_count": len(test),
    }
