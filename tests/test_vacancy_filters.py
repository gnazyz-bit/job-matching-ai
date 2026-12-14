
import pandas as pd
import pytest

from job_matching.domain.models import Resume

from job_matching.matching.vacancy_filters import (
    parse_location_restrictions,
    check_location_eligibility,
    check_vacancy_expiration,
    filter_vacancies,
)
from job_matching.services.himalayas_matching_service import (
    match_himalayas_vacancies,
)

# Resume country tests

def test_resume_country_is_preserved():
    resume = Resume(
        target_position="Data Analyst",
        country="Kazakhstan",
    )

    assert resume.country == "Kazakhstan"


def test_resume_country_is_optional():
    resume = Resume(
        target_position="Data Analyst"
    )

    assert resume.country is None


def test_resume_country_is_trimmed():
    resume = Resume(
        target_position="Data Analyst",
        country=" Kazakhstan ",
    )

    assert resume.country == "Kazakhstan"


def test_resume_empty_country():
    resume = Resume(
        target_position="Data Analyst",
        country="   ",
    )

    assert resume.country is None


# Location parsing tests

@pytest.mark.parametrize(
    "value, expected",
    [
        ("['Kazakhstan']", ["kazakhstan"]),
        (
            "['United States', 'Canada']",
            ["united states", "canada"],
        ),
        (
            ["Kazakhstan", "Germany"],
            ["kazakhstan", "germany"],
        ),
        ("[' KAZAKHSTAN ']", ["kazakhstan"]),
        ("[]", []),
        (None, None),
        (float("nan"), None),
        ("invalid data", None),
        ("['Kazakhstan', 123]", None),
    ],
)
def test_parse_location_restrictions(value, expected):
    assert parse_location_restrictions(value) == expected


# Geographical eligibility tests

@pytest.mark.parametrize(
    "country, restrictions, expected",
    [
        (
            "Kazakhstan",
            "['Kazakhstan']",
            "eligible",
        ),
        (
            "Kazakhstan",
            "['Kazakhstan', 'Germany']",
            "eligible",
        ),
        (
            "Kazakhstan",
            "['United States']",
            "ineligible",
        ),
        (
            "Kazakhstan",
            "['Portugal']",
            "ineligible",
        ),
        (
            "kazakhstan",
            "['KAZAKHSTAN']",
            "eligible",
        ),
        (
            " Kazakhstan ",
            "['Kazakhstan']",
            "eligible",
        ),
        (
            "Kazakhstan",
            "[]",
            "unknown",
        ),
        (
            None,
            "['United States']",
            "unknown",
        ),
        (
            "Kazakhstan",
            None,
            "unknown",
        ),
        (
            "Kazakhstan",
            "invalid data",
            "unknown",
        ),
    ],
)
def test_location_eligibility(
    country, restrictions, expected
):
    assert check_location_eligibility(
        country,
        restrictions,
    ) == expected


# Vacancy expiration tests

NOW = pd.Timestamp(
    "2026-12-14T12:00:00Z"
)


@pytest.mark.parametrize(
    "expires_at, expected",
    [
        (
            NOW.timestamp() + 3600,
            "eligible",
        ),
        (
            NOW.timestamp() - 3600,
            "ineligible",
        ),
        (
            NOW.timestamp(),
            "ineligible",
        ),
        (
            str(int(NOW.timestamp() + 3600)),
            "eligible",
        ),
        (None, "unknown"),
        (float("nan"), "unknown"),
        ("invalid date", "unknown"),
        (0, "unknown"),
        (-1, "unknown"),
    ],
)
def test_vacancy_expiration(expires_at, expected):
    assert check_vacancy_expiration(
        expires_at,
        now=NOW,
    ) == expected

@pytest.fixture
def sample_vacancies():
    future = NOW.timestamp() + 3600
    past = NOW.timestamp() - 3600

    return pd.DataFrame(
        [
            {
                "id": "1",
                "title": "Data Analyst",
                "location_restrictions": "['Kazakhstan']",
                "expires_at": future,
            },
            {
                "id": "2",
                "title": "Data Analyst",
                "location_restrictions": "['United States']",
                "expires_at": future,
            },
            {
                "id": "3",
                "title": "Data Analyst",
                "location_restrictions": "['Kazakhstan']",
                "expires_at": past,
            },
            {
                "id": "4",
                "title": "Data Analyst",
                "location_restrictions": "[]",
                "expires_at": future,
            },
            {
                "id": "5",
                "title": "Data Analyst",
                "location_restrictions": "['Kazakhstan']",
                "expires_at": None,
            },
            {
                "id": "6",
                "title": "Data Analyst",
                "location_restrictions": "['United States']",
                "expires_at": past,
            },
        ]
    )


def test_filter_vacancies_keeps_eligible(
    sample_vacancies,
):
    filtered, stats = filter_vacancies(
        sample_vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    assert filtered["id"].tolist() == [
        "1", "4", "5"
    ]


def test_filter_vacancies_statistics(
    sample_vacancies,
):
    filtered, stats = filter_vacancies(
        sample_vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    assert stats["total"] == 6
    assert stats["remaining"] == 3
    assert stats["excluded"] == 3

    assert stats["expired"] == 2
    assert stats["location_ineligible"] == 2

    assert stats["unknown_location"] == 1
    assert stats["unknown_expiration"] == 1


def test_filter_vacancies_preserves_statuses(
    sample_vacancies,
):
    filtered, _ = filter_vacancies(
        sample_vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    statuses = filtered.set_index("id")

    assert statuses.loc["1", "location_status"] == "eligible"
    assert statuses.loc["4", "location_status"] == "unknown"

    assert statuses.loc["1", "expiration_status"] == "eligible"
    assert statuses.loc["5", "expiration_status"] == "unknown"


def test_filter_vacancies_unknown_country(
    sample_vacancies,
):
    filtered, stats = filter_vacancies(
        sample_vacancies,
        country=None,
        now=NOW,
    )

    assert filtered["id"].tolist() == [
        "1", "2", "4", "5"
    ]

    assert stats["location_ineligible"] == 0


def test_filter_vacancies_empty_dataframe():
    vacancies = pd.DataFrame(
        columns=["id", "title"]
    )

    filtered, stats = filter_vacancies(
        vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    assert filtered.empty
    assert stats["total"] == 0
    assert stats["remaining"] == 0


def test_filter_vacancies_missing_columns():
    vacancies = pd.DataFrame(
        [{"id": "1", "title": "Data Analyst"}]
    )

    filtered, stats = filter_vacancies(
        vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    assert len(filtered) == 1
    assert stats["unknown_location"] == 1
    assert stats["unknown_expiration"] == 1


def test_filter_vacancies_all_excluded(
    sample_vacancies,
):
    vacancies = sample_vacancies[
        sample_vacancies["id"].isin(["2", "3", "6"])
    ]

    filtered, stats = filter_vacancies(
        vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    assert filtered.empty
    assert stats["excluded"] == 3
    assert stats["remaining"] == 0


def test_filter_vacancies_does_not_modify_input(
    sample_vacancies,
):
    original = sample_vacancies.copy(deep=True)

    filter_vacancies(
        sample_vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    pd.testing.assert_frame_equal(
        sample_vacancies,
        original,
    )


def test_filter_vacancies_resets_index(
    sample_vacancies,
):
    filtered, _ = filter_vacancies(
        sample_vacancies,
        country="Kazakhstan",
        now=NOW,
    )

    assert filtered.index.tolist() == [0, 1, 2]

def test_baseline_applies_vacancy_filters(
    sample_vacancies,
):
    resume = Resume(
        target_position="Data Analyst",
        country="Kazakhstan",
        skills=["Python", "SQL"],
        experience_years=3,
    )

    vacancies = sample_vacancies.copy()

    vacancies["description"] = "Python and SQL"
    vacancies["seniority"] = "mid-level"

    now = pd.Timestamp.now(tz="UTC").timestamp()

    vacancies["expires_at"] = [
        now + 86400,
        now + 86400,
        now - 86400,
        now + 86400,
        None,
        now - 86400,
    ]

    ranked = match_himalayas_vacancies(
        resume,
        vacancies,
    )

    assert set(ranked["id"]) == {
        "1", "4", "5"
    }


def test_baseline_handles_all_vacancies_excluded():
    resume = Resume(
        target_position="Data Analyst",
        country="Kazakhstan",
    )

    vacancies = pd.DataFrame(
        [
            {
                "id": "1",
                "title": "Data Analyst",
                "description": "Python and SQL",
                "location_restrictions": "['United States']",
                "expires_at": (
                    pd.Timestamp.now(tz="UTC").timestamp()
                    + 86400
                ),
            }
        ]
    )

    ranked = match_himalayas_vacancies(
        resume,
        vacancies,
    )

    assert ranked.empty


def test_baseline_preserves_unknown_status():
    resume = Resume(
        target_position="Data Analyst",
        country="Kazakhstan",
    )

    vacancies = pd.DataFrame(
        [
            {
                "id": "1",
                "title": "Data Analyst",
                "description": "Python and SQL",
                "location_restrictions": "[]",
                "expires_at": None,
            }
        ]
    )

    ranked = match_himalayas_vacancies(
        resume,
        vacancies,
    )

    assert len(ranked) == 1
    assert ranked.iloc[0]["location_status"] == "unknown"
    assert ranked.iloc[0]["expiration_status"] == "unknown"
