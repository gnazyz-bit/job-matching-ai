
import pytest

from job_matching.ml.features import experience_fit
from job_matching.services.himalayas_matching_service import (
    calculate_seniority_score,
)


@pytest.mark.parametrize(
    "years, seniority, expected",
    [
        (0, ["junior"], 1.0),
        (0, ["mid-level"], 0.0),
        (1, ["mid-level"], 0.5),
        (2, ["mid-level"], 1.0),
        (3, ["senior"], 0.6),
        (5, ["senior"], 1.0),
        (4, ["director"], 0.5),
        (8, ["director"], 1.0),
        (None, ["senior"], 0.5),
        (None, ["junior"], 0.5),
        (3, [], 0.5),
        (3, "unknown", 0.5),
    ],
)
def test_experience_matching(years, seniority, expected):
    assert experience_fit(
        years, seniority
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "years, seniority",
    [
        (0, ["junior"]),
        (1, ["mid-level"]),
        (3, ["senior"]),
        (5, ["senior"]),
        (4, ["director"]),
        (8, ["director"]),
        (None, ["senior"]),
        (3, []),
    ],
)
def test_baseline_and_ml_experience_consistency(
    years, seniority
):
    baseline_score = calculate_seniority_score(
        years, seniority
    )

    ml_score = experience_fit(
        years, seniority
    )

    assert baseline_score == pytest.approx(ml_score)
