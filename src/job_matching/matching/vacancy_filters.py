
"""Shared vacancy eligibility filters."""

from __future__ import annotations

import ast
import math

import pandas as pd


ELIGIBLE = "eligible"
INELIGIBLE = "ineligible"
UNKNOWN = "unknown"


def parse_location_restrictions(
    value: object,
) -> list[str] | None:
    """Parse and normalize vacancy location restrictions."""

    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            return None

    if not isinstance(value, list):
        return None

    if any(
        not isinstance(item, str)
        or not item.strip()
        for item in value
    ):
        return None

    return [
        item.strip().casefold()
        for item in value
    ]


def check_location_eligibility(
    country: str | None,
    restrictions: object,
) -> str:
    """Check whether a candidate can access a vacancy."""

    if not isinstance(country, str):
        return UNKNOWN

    normalized_country = country.strip().casefold()

    if not normalized_country:
        return UNKNOWN

    countries = parse_location_restrictions(
        restrictions
    )

    if not countries:
        return UNKNOWN

    if normalized_country in countries:
        return ELIGIBLE

    return INELIGIBLE


def check_vacancy_expiration(
    expires_at: object,
    now: pd.Timestamp | None = None,
) -> str:
    """Check vacancy expiration using Unix timestamps."""

    if isinstance(expires_at, bool):
        return UNKNOWN

    try:
        timestamp = float(expires_at)
    except (TypeError, ValueError, OverflowError):
        return UNKNOWN

    if not math.isfinite(timestamp):
        return UNKNOWN

    if timestamp <= 0:
        return UNKNOWN

    expiration = pd.to_datetime(
        timestamp,
        unit="s",
        utc=True,
        errors="coerce",
    )

    if pd.isna(expiration):
        return UNKNOWN

    if now is None:
        now = pd.Timestamp.now(tz="UTC")
    else:
        now = pd.Timestamp(now)

        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        else:
            now = now.tz_convert("UTC")

    if expiration <= now:
        return INELIGIBLE

    return ELIGIBLE

def filter_vacancies(
    vacancies: pd.DataFrame,
    country: str | None = None,
    now: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter vacancies by location and expiration."""

    # 1. Preserve the original DataFrame.
    filtered = vacancies.copy()

    # 2. Use the same reference time for all vacancies.
    if now is None:
        now = pd.Timestamp.now(tz="UTC")

    # 3. Handle missing columns.
    if "location_restrictions" not in filtered.columns:
        filtered["location_restrictions"] = None

    if "expires_at" not in filtered.columns:
        filtered["expires_at"] = None

    # 4. Check geographical eligibility.
    filtered["location_status"] = (
        filtered["location_restrictions"].apply(
            lambda value: check_location_eligibility(
                country,
                value,
            )
        )
    )

    # 5. Check vacancy expiration.
    filtered["expiration_status"] = (
        filtered["expires_at"].apply(
            lambda value: check_vacancy_expiration(
                value,
                now=now,
            )
        )
    )

    # 6. Identify vacancies that must be excluded.
    expired = (
        filtered["expiration_status"] == INELIGIBLE
    )

    location_ineligible = (
        filtered["location_status"] == INELIGIBLE
    )

    excluded = expired | location_ineligible

    # 7. Collect filtering statistics.
    stats = {
        "total": len(filtered),
        "expired": int(expired.sum()),
        "location_ineligible": int(
            location_ineligible.sum()
        ),
        "unknown_location": int(
            (filtered["location_status"] == UNKNOWN).sum()
        ),
        "unknown_expiration": int(
            (filtered["expiration_status"] == UNKNOWN).sum()
        ),
        "excluded": int(excluded.sum()),
        "remaining": int((~excluded).sum()),
    }

    # 8. Keep eligible and unconfirmed vacancies.
    filtered = filtered.loc[
        ~excluded
    ].reset_index(drop=True)

    return filtered, stats
