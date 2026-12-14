
"""Shared experience matching logic."""

import ast
import math


def parse_levels(value: object) -> str:
    """Normalize vacancy seniority information."""

    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass

    if isinstance(value, (list, tuple, set)):
        return " ".join(
            str(level).strip().casefold()
            for level in value
        )

    if value is None:
        return ""

    return str(value).strip().casefold()


def calculate_experience_fit(
    experience_years: float | None,
    seniority: object,
) -> float:
    """Estimate experience compatibility from 0 to 1."""

    # Unknown experience is not the same as zero experience.
    if experience_years is None:
        return 0.5

    years = float(experience_years)

    if not math.isfinite(years) or years < 0:
        return 0.5

    level = parse_levels(seniority)

    if any(s in level for s in ("director", "executive")):
        threshold = 8

    elif any(s in level for s in ("senior", "lead")):
        threshold = 5

    elif any(
        s in level
        for s in ("mid-level", "mid level", "mid", "manager")
    ):
        threshold = 2

    elif any(s in level for s in ("entry", "junior", "intern")):
        threshold = 0

    else:
        return 0.5

    if threshold == 0:
        return 1.0

    return min(1.0, years / threshold)
