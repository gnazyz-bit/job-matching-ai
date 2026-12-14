
"""Save and load trained model artifacts."""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.utils.validation import check_is_fitted

from job_matching.ml.features import FEATURES


ARTIFACT_VERSION = 1


def save_artifacts(result, model_dir):
    """Save the trained classifier and vectorizer."""

    output = Path(model_dir)
    output.mkdir(parents=True, exist_ok=True)

    classifier = result["classifier"]
    vectorizer = result["vectorizer"]

    check_is_fitted(classifier)
    check_is_fitted(vectorizer)

    joblib.dump(
        classifier,
        output / "classifier.joblib",
    )

    joblib.dump(
        vectorizer,
        output / "vectorizer.joblib",
    )

    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "model_type": "LogisticRegression",
        "vectorizer_type": "TfidfVectorizer",
        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "sklearn_version": sklearn.__version__,
        "features": list(FEATURES),
        "train_count": result["train_count"],
        "test_count": result["test_count"],
        "label_type": "weak_rule_based_labels",
        "random_state": 42,
        "test_size": 0.2,
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    result["training_pairs"].to_csv(
        output / "training_pairs.csv",
        index=False,
    )

    (output / "evaluation.txt").write_text(
        result["metrics"],
        encoding="utf-8",
    )

    return metadata


def load_artifacts(model_dir):
    """Load previously trained model artifacts."""

    folder = Path(model_dir)

    required_files = (
        "classifier.joblib",
        "vectorizer.joblib",
        "metadata.json",
    )

    missing = [
        name
        for name in required_files
        if not (folder / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing model artifacts: "
            + ", ".join(missing)
            + ". Train the model first."
        )

    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if metadata.get("artifact_version") != ARTIFACT_VERSION:
        raise ValueError(
            "Unsupported artifact version. Retrain the model."
        )

    if metadata.get("features") != list(FEATURES):
        raise ValueError(
            "Model feature schema does not match "
            "the current project. Retrain the model."
        )

    if metadata.get("sklearn_version") != sklearn.__version__:
        raise ValueError(
            "scikit-learn version mismatch. "
            "Retrain the model."
        )

    classifier = joblib.load(
        folder / "classifier.joblib"
    )

    vectorizer = joblib.load(
        folder / "vectorizer.joblib"
    )

    check_is_fitted(classifier)
    check_is_fitted(vectorizer)

    if list(classifier.feature_names_in_) != list(FEATURES):
        raise ValueError(
            "Classifier features do not match "
            "the current project."
        )

    return classifier, vectorizer, metadata
