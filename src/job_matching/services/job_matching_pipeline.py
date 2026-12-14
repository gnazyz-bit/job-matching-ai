
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from job_matching.data.resume_repository import ResumeRepository
from job_matching.matching.vacancy_filters import (
    filter_vacancies,
    UNKNOWN,
)
from job_matching.ml.features import (
    FEATURES,
    create_features,
    minimum_experience_years,
    parse_levels,
    safe_text,
)
from job_matching.ml.artifacts import load_artifacts
from job_matching.services.cover_letter_service import create_cover_letter
from job_matching.services.recommendation_service import (
    matching_reasons,
    resume_advice,
)


def load_vacancies(vacancies_path):
    """Load and validate vacancy data."""

    vacancies = pd.read_csv(vacancies_path)

    required = {"title", "description"}
    missing = required - set(vacancies.columns)

    if missing:
        raise ValueError(
            "Missing vacancy columns: "
            + ", ".join(sorted(missing))
        )

    valid_titles = vacancies["title"].notna() & (
        vacancies["title"].astype(str).str.strip().ne("")
    )

    return vacancies.loc[
        valid_titles
    ].reset_index(drop=True)


def build_filter_summary(country, stats):
    """Build a human-readable filtering report."""

    lines = [
        "VACANCY ELIGIBILITY FILTERING:",
        f"Candidate country: {country or 'Not provided'}",
        f"Total vacancies: {stats['total']}",
        f"Expired vacancies: {stats['expired']}",
        (
            "Location-ineligible vacancies: "
            f"{stats['location_ineligible']}"
        ),
        (
            "Vacancies with unconfirmed location: "
            f"{stats['unknown_location']}"
        ),
        (
            "Vacancies with unconfirmed expiration: "
            f"{stats['unknown_expiration']}"
        ),
        f"Total excluded vacancies: {stats['excluded']}",
        f"Remaining vacancies: {stats['remaining']}",
        "Exclusion reasons may overlap.",
    ]

    if stats["unknown_location"] > 0:
        lines.append(
            "WARNING: Unconfirmed geographical eligibility "
            "requires manual verification."
        )

    if stats["unknown_expiration"] > 0:
        lines.append(
            "WARNING: Unconfirmed vacancy expiration "
            "requires manual verification."
        )

    return lines


def score_candidates(resume, vacancies, model, vectorizer):
    """Calculate features and score candidate-vacancy pairs."""

    candidates = create_features(
        [resume],
        vacancies,
        vectorizer=vectorizer,
    )

    candidates["model_score"] = model.predict_proba(
        candidates[FEATURES]
    )[:, 1]

    seniorities = candidates["vacancy_id"].map(
        lambda index: parse_levels(
            vacancies.iloc[int(index)].get(
                "seniority", ""
            )
        )
    )

    experience_factor = np.where(
        seniorities.str.contains(
            "senior|lead|director|executive",
            regex=True,
        ),
        np.where(
            candidates["experience_fit"] < 0.38,
            0.15,
            1.0,
        ),
        np.where(
            candidates["experience_fit"] < 0.38,
            0.65,
            1.0,
        ),
    )

    candidates["match_score"] = (
        candidates["model_score"] * experience_factor
    )

    candidates = candidates.loc[
        candidates["role_overlap"] >= 0.67
    ].copy()

    return candidates


def apply_minimum_experience(
    candidates,
    vacancies,
    resume,
):
    """Filter candidates below a stated experience minimum."""

    candidates = candidates.copy()

    candidates["minimum_experience_years"] = (
        candidates["vacancy_id"].map(
            lambda index: minimum_experience_years(
                safe_text(
                    vacancies.at[index, "description"]
                )
            )
        )
    )

    years = resume.get("experience_years")

    if years is None:
        summary = (
            "Resume experience was not provided. "
            "Stated minimums must be checked."
        )

        return candidates, summary

    below_minimum = (
        candidates["minimum_experience_years"].gt(years)
    )

    excluded_count = int(below_minimum.sum())

    candidates = candidates.loc[
        ~below_minimum
    ].copy()

    summary = (
        "Vacancies excluded because the resume "
        "is below a stated minimum: "
        f"{excluded_count}"
    )

    return candidates, summary


def rank_candidates(candidates, vacancies):
    """Rank candidates and attach original vacancy data."""

    vacancy_columns = (
        "id",
        "title",
        "company",
        "url",
        "seniority",
        "salary_from",
        "salary_to",
        "salary_currency",
        "salary_period",
        "location_restrictions",
        "expires_at",
        "location_status",
        "expiration_status",
    )

    columns = [
        column
        for column in vacancy_columns
        if column in vacancies.columns
    ]

    if candidates.empty:
        return pd.DataFrame(
            columns=[
                *candidates.columns,
                *columns,
            ]
        )

    candidates = candidates.sort_values(
        "match_score",
        ascending=False,
    ).reset_index(drop=True)

    return candidates.merge(
        vacancies[columns],
        left_on="vacancy_id",
        right_index=True,
        how="left",
    )


def build_report(
    ranked,
    vacancies,
    resume,
    chosen_rank,
    filter_summary,
    experience_summary,
    metrics,
):
    """Build recommendations and the final text report."""

    lines = [
        "JOB MATCHING AI - HIMALAYAS",
        "",
        "TRAINING NOTE: Labels were generated by rules, not human annotation.",
        "Model scores are not verified probabilities of hiring suitability.",
        "",
        *filter_summary,
        "",
        experience_summary,
        "",
        "RECOMMENDED VACANCIES:",
    ]

    if ranked.empty:
        if vacancies.empty:
            lines.append(
                "No vacancies remained after eligibility filtering."
            )
        else:
            lines.append(
                "No sufficiently matching vacancies were found."
            )

        lines.extend([
            "",
            "RESUME SUGGESTIONS:",
            "No vacancy-specific suggestions are available.",
            "",
            "COVER LETTER:",
            "Not generated because no suitable vacancy was selected.",
        ])

    else:
        if not 1 <= chosen_rank <= min(5, len(ranked)):
            raise ValueError(
                "Chosen rank must refer to one of "
                "the first five recommendations"
            )

        selected = ranked.iloc[chosen_rank - 1]

        vacancy = vacancies.iloc[
            int(selected["vacancy_id"])
        ]

        for index, row in ranked.head(5).iterrows():
            lines.append(
                f"{index + 1}. {row['title']} - "
                f"{safe_text(row.get('company'))}"
            )

            reasons = "; ".join(
                matching_reasons(row)
            )

            lines.append(
                f"   Model score: {row['match_score']:.3f}"
                f" | Why: {reasons}"
            )

            if row["location_status"] == UNKNOWN:
                lines.append(
                    "   WARNING: Geographical eligibility "
                    "is not confirmed."
                )

            if row["expiration_status"] == UNKNOWN:
                lines.append(
                    "   WARNING: Vacancy expiration "
                    "is not confirmed."
                )

            minimum = row["minimum_experience_years"]

            if pd.notna(minimum):
                lines.append(
                    f"   Stated minimum experience: "
                    f"{minimum:g} year(s)"
                )
            else:
                lines.append(
                    "   Minimum experience could not be "
                    "determined from the description."
                )

            lines.append(
                f"   URL: {safe_text(row.get('url'))}"
            )

        lines.extend([
            "",
            f"RESUME SUGGESTIONS (vacancy #{chosen_rank}):",
        ])

        lines.extend(
            "- " + suggestion
            for suggestion in resume_advice(
                selected,
                resume,
            )
        )

        lines.extend([
            "",
            f"COVER LETTER (vacancy #{chosen_rank}):",
            create_cover_letter(
                resume,
                vacancy,
                selected["matched_skills"],
            ),
        ])

    lines.extend([
        "",
        "PREVIOUS TRAINING EVALUATION ON HELD-OUT RULE-LABELED PAIRS:",
        metrics,
        "This evaluation does not measure real-world hiring accuracy.",
    ])

    return lines

def save_results(ranked, lines, output_dir):
    """Save ranked vacancies and the text report."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    ranked.to_csv(
        output / "ranked_vacancies.csv",
        index=False,
    )

    report = "\n".join(lines) + "\n"

    (output / "recommendations_and_letter.txt").write_text(
        report,
        encoding="utf-8",
    )

    return report


def run_pipeline(
    resume_path,
    vacancies_path,
    output_dir,
    chosen_rank=1,
    model_dir="models",
):
    resume_object = ResumeRepository().load(
        str(resume_path)
    )

    resume = resume_object.model_dump()

    # Load and validate vacancies.
    vacancies = load_vacancies(vacancies_path)

    # Apply hard eligibility filters before ML scoring.
    country = resume.get("country")

    vacancies, filter_stats = filter_vacancies(
        vacancies,
        country=country,
    )

    filter_summary = build_filter_summary(
        country,
        filter_stats,
    )

    # Load previously trained model artifacts.
    model, vectorizer, metadata = load_artifacts(
        model_dir
    )

    train_count = metadata["train_count"]
    test_count = metadata["test_count"]

    evaluation_path = Path(model_dir) / "evaluation.txt"

    metrics = (
        evaluation_path.read_text(encoding="utf-8")
        if evaluation_path.is_file()
        else "Training evaluation report is unavailable."
    )

    # Handle empty datasets without calling the model.
    if vacancies.empty:
        candidates = pd.DataFrame(
            columns=[
                "profile_id",
                "vacancy_id",
                *FEATURES,
                "matched_skills",
                "mentioned_skills",
                "model_score",
                "match_score",
                "minimum_experience_years",
            ]
        )

        experience_summary = (
            "Experience filtering was not performed "
            "because no vacancies remained."
        )

    else:
        candidates = score_candidates(
            resume,
            vacancies,
            model,
            vectorizer,
        )

        candidates, experience_summary = (
            apply_minimum_experience(
                candidates,
                vacancies,
                resume,
            )
        )

    # Preserve vacancy information and eligibility statuses.
    ranked = rank_candidates(candidates, vacancies)
    # Common report header.
    lines = build_report(
        ranked=ranked,
        vacancies=vacancies,
        resume=resume,
        chosen_rank=chosen_rank,
        filter_summary=filter_summary,
        experience_summary=experience_summary,
        metrics=metrics,
    )

    report = save_results(
        ranked,
        lines,
        output_dir,
    )

    return {
        "report": report,
        "training_count": train_count,
        "test_count": test_count,
        "ranked_count": len(ranked),
        "filter_stats": filter_stats,
    }
