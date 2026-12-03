from __future__ import annotations

import ast
import re
from collections.abc import Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROLES = {
    "Data Analyst": ["Python", "SQL", "Excel", "Power BI", "Pandas", "Tableau"],
    "Data Engineer": ["Python", "SQL", "Spark", "Databricks", "AWS"],
    "Software Engineer": ["Python", "Java", "JavaScript", "Git", "Docker"],
    "Product Manager": ["Product Management", "Roadmap", "Analytics", "Agile"],
    "Project Manager": ["Project Management", "Agile", "Scrum", "Jira"],
    "Marketing Specialist": ["SEO", "Google Analytics", "Marketing", "Content"],
    "Sales Representative": ["Sales", "CRM", "Salesforce", "Negotiation"],
    "UX Designer": ["Figma", "UX", "UI", "Prototyping"],
    "Customer Support": ["Customer Support", "Zendesk", "Communication"],
    "Financial Analyst": ["Excel", "Financial Modeling", "Finance", "SQL"],
}

SKILL_TERMS = sorted({s for skills in ROLES.values() for s in skills} | {
    "Data Analysis", "Data Visualization", "DAX", "Power Query", "R", "React", "Kubernetes",
}, key=len, reverse=True)
ROLE_STOP = {"junior", "senior", "mid", "level", "lead", "remote", "intern", "associate", "staff", "principal", "ii", "iii", "i"}
FEATURES = ["title_similarity", "role_overlap", "skill_overlap", "experience_fit", "salary_fit", "salary_known"]


def normalize_title(title: str) -> str:
    """Use one spelling for Fullstack, Full-Stack, and Full Stack."""
    return re.sub(r"\bfull[\s‐‑‒–—-]*stack\b", "full stack", title.lower())


def tokens(text):
    return {t for t in re.findall(r"[a-z]+", str(text).lower()) if len(t) > 2 and t not in ROLE_STOP}

def safe_text(value):
    return "" if pd.isna(value) else str(value)

def skills_in(text: str, skill_terms: Iterable[str]) -> set[str]:
    found = set()
    for skill in skill_terms:
        # Keep single-letter skills case-sensitive and distinguish C from C++ and C#.
        ending = r"(?![\w+#])" if len(skill) == 1 else r"(?!\w)"
        flags = 0 if len(skill) == 1 else re.IGNORECASE
        if re.search(r"(?<!\w)" + re.escape(skill) + ending, text, flags):
            found.add(skill)
    return found

def parse_levels(value):
    if isinstance(value, list):
        return " ".join(str(x) for x in value).lower()
    value = safe_text(value)
    try:
        decoded = ast.literal_eval(value)
        if isinstance(decoded, list):
            return " ".join(str(x) for x in decoded).lower()
    except (ValueError, SyntaxError):
        pass
    return value.lower()


def minimum_experience_years(description: str) -> float | None:
    """Read numeric minimums in English requirement lines."""
    minimums = []
    optional_section = False
    for raw_line in description.lower().splitlines():
        line = re.sub(r"^\W+", "", raw_line).rstrip()
        if re.fullmatch(
            r"(?:preferred|desired|optional|bonus|nice[- ]to[- ]have)(?:\s+[a-z -]+)?:?",
            line,
        ):
            optional_section = True
            continue
        if line.endswith(":") or line in {"requirements", "qualifications", "responsibilities", "benefits"}:
            optional_section = False
        if optional_section or re.search(
            r"\b(?:preferred|desirable|optional|not required|nice[- ]to[- ]have|"
            r"a plus|or equivalent|or strong|education or experience|may be substituted)\b",
            line,
        ):
            continue

        match = re.match(
            r"(?P<explicit>minimum(?: of)?\s+|at least\s+)?"
            r"(?P<years>\d+(?:\.\d+)?)"
            r"(?:\s*(?:[-–—]|to)\s*\d+(?:\.\d+)?)?"
            r"\s*(?:\+|or more)?\s+years?\b",
            line,
        )
        if match and (
            match["explicit"]
            or re.search(r"\bexperience\b|^\s+working\b", line[match.end():])
        ):
            minimums.append(float(match["years"]))

    return max(minimums, default=None)


def experience_fit(years, level):
    level = parse_levels(level)
    years = float(years or 0)
    if any(s in level for s in ("director", "executive")):
        threshold = 8
    elif any(s in level for s in ("senior", "lead")):
        threshold = 5
    elif any(s in level for s in ("mid-level", "mid level", "manager")):
        threshold = 2
    elif any(s in level for s in ("entry", "junior", "intern")):
        threshold = 0
    else:
        return 0.5
    return 1.0 if years >= threshold else max(0.0, years / max(threshold, 1))

def salary_fit(expected, expected_currency, vacancy):
    """Only compare like-for-like currency; resume expectation assumed monthly."""
    amount = float(expected or 0)
    if not amount:
        return 0.5, 0.0
    currency = str(expected_currency or "").strip().upper()
    vc = safe_text(vacancy.get("salary_currency", "")).upper()
    if not currency or not vc or currency != vc:
        return 0.5, 0.0
    period = safe_text(vacancy.get("salary_period", "")).lower()
    top = pd.to_numeric(vacancy.get("salary_to"), errors="coerce")
    bottom = pd.to_numeric(vacancy.get("salary_from"), errors="coerce")
    upper = top if pd.notna(top) else bottom
    if pd.isna(upper) or upper <= 0:
        return 0.5, 0.0
    if "annual" in period or "year" in period:
        upper = upper / 12
    elif "month" not in period:
        return 0.5, 0.0
    return (1.0 if amount <= upper else max(0.0, upper / amount)), 1.0

def create_profiles(real):
    profiles = []
    for role, role_skills in ROLES.items():
        for years in (0, 3, 7):
            profiles.append({"target_position": ("Junior " if years == 0 else "") + role,
                             "skills": role_skills[: (3 if years == 0 else len(role_skills))],
                             "experience_years": years,
                             "expected_salary": 2500 if years == 0 else (4500 if years == 3 else 7500),
                             "salary_currency": "USD"})
    profiles.append(real)
    return profiles

def create_features(profiles, df):
    titles = df["title"].fillna("").astype(str).map(normalize_title).tolist()
    target_positions = [normalize_title(resume["target_position"]) for resume in profiles]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(titles + target_positions)
    similarity = cosine_similarity(matrix[len(titles):], matrix[:len(titles)])
    profile_skills = [
        [skill.strip() for skill in resume.get("skills", []) if skill.strip()]
        for resume in profiles
    ]
    skill_terms = {skill.lower(): skill for skill in SKILL_TERMS}
    for skills in profile_skills:
        for skill in skills:
            skill_terms.setdefault(skill.lower(), skill)
    vacancy_skills = [
        skills_in(safe_text(description), skill_terms.values())
        for description in df["description"]
    ]
    vacancy_levels = [parse_levels(v) for v in df["seniority"].tolist()] if "seniority" in df else [""] * len(df)
    records = []
    for person_index, resume in enumerate(profiles):
        target_title = target_positions[person_index]
        own_tokens = tokens(target_title)
        owned_skills = {skill.lower() for skill in profile_skills[person_index]}
        normalized_role = " ".join(
            word for word in re.findall(r"[a-z]+", target_title) if word not in ROLE_STOP
        )
        for vacancy_index, (_, vacancy) in enumerate(df.iterrows()):
            vacancy_title = titles[vacancy_index]
            vac_tokens = tokens(vacancy_title)
            vacancy_words = " ".join(re.findall(r"[a-z]+", vacancy_title))
            exact_role = bool(normalized_role and re.search(r"(?<!\w)" + re.escape(normalized_role) + r"(?!\w)", vacancy_words))
            overlap = 1.0 if exact_role else len(own_tokens & vac_tokens) / max(len(own_tokens | vac_tokens), 1)
            mentioned = vacancy_skills[vacancy_index]
            matched = sorted((s for s in mentioned if s.lower() in owned_skills), key=str.lower)
            skill_overlap = len(matched) / max(len(owned_skills), 1)
            sf, sk = salary_fit(resume.get("expected_salary"), resume.get("salary_currency"), vacancy)
            records.append({"profile_id": person_index, "vacancy_id": vacancy_index,
                            "title_similarity": float(similarity[person_index, vacancy_index]),
                            "role_overlap": float(overlap), "skill_overlap": float(skill_overlap),
                            "experience_fit": experience_fit(resume.get("experience_years", 0), vacancy_levels[vacancy_index]),
                            "salary_fit": sf, "salary_known": sk,
                            "matched_skills": ", ".join(matched),
                            "mentioned_skills": ", ".join(sorted(mentioned, key=str.lower))})
    return pd.DataFrame.from_records(records)
