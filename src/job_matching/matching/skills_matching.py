
"""Skill mention matching for Himalayas vacancies."""

import re
from typing import Dict, List

SKILL_PATTERNS = {
    "Python": r"\bpython\b",
    "SQL": r"\bsql\b",
    "Pandas": r"\bpandas\b",
    "Excel": r"\bexcel\b",
    "Power BI": r"\bpower\s*bi\b",
    "Tableau": r"\btableau\b",
    "Data Analysis": r"\bdata\s+analys(?:is|t|ts)\b",
    "Data Visualization": r"\bdata\s+visuali[sz]ation\b",
    "R": r"(?<!\w)R(?![\w+#])",
    "Spark": r"\bspark\b",
    "Databricks": r"\bdatabricks\b",
    "DAX": r"\bdax\b",
    "Power Query": r"\bpower\s+query\b",
}


ADDITIONAL_SKILLS = (
    # Software engineering and data engineering
    "AWS",
    "Java",
    "JavaScript",
    "TypeScript",
    "Git",
    "Docker",
    "Kubernetes",
    "React",
    "Node.js",
    "Express",
    "PostgreSQL",
    "REST APIs",
    "Jest",

    # Product and project management
    "Product Management",
    "Project Management",
    "Roadmap",
    "Analytics",
    "Agile",
    "Scrum",
    "Jira",
    "Risk Management",
    "Stakeholder Management",
    "Project Planning",
    "Budget Management",

    # Marketing
    "SEO",
    "Google Analytics",
    "Marketing",
    "Content",

    # Sales
    "Sales",
    "CRM",
    "Salesforce",
    "Negotiation",

    # Design
    "Figma",
    "UX",
    "UI",
    "Prototyping",

    # Customer support
    "Customer Support",
    "Zendesk",
    "Communication",

    # Finance
    "Financial Modeling",
    "Finance",

    # Cooking and food preparation
    "Cooking",
    "Food Preparation",
    "Food Safety",
    "Kitchen Equipment",
    "Приготовление горячих и холодных блюд",
    "Работа по технологическим картам",
    "Подготовка и обработка продуктов",
    "Контроль качества и сроков годности продуктов",
    "Соблюдение санитарных норм",
    "Работа с кухонным оборудованием",
)

for skill in ADDITIONAL_SKILLS:
    SKILL_PATTERNS.setdefault(
        skill,
        r"(?<!\w)" + re.escape(skill) + r"(?!\w)",
    )


def extract_skills(text: str) -> List[str]:
    """Find known skill mentions in vacancy text."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    found = []

    for skill, pattern in SKILL_PATTERNS.items():
        flags = 0 if len(skill) == 1 else re.IGNORECASE

        if re.search(pattern, text, flags=flags):
            found.append(skill)

    return found

def match_skills(
    candidate_skills: List[str],
    vacancy_text: str,
) -> Dict[str, object]:
    """Compare candidate skills with vacancy text mentions."""

    if not isinstance(candidate_skills, list):
        raise TypeError("Candidate skills must be a list.")

    if any(
        not isinstance(skill, str)
        for skill in candidate_skills
    ):
        raise TypeError("Every candidate skill must be a string.")

    vacancy_skills = extract_skills(vacancy_text)

    normalized_candidate = {
        skill.strip().casefold()
        for skill in candidate_skills
        if skill.strip()
    }

    matched = [
        skill
        for skill in vacancy_skills
        if skill.casefold() in normalized_candidate
    ]

    unmatched = [
        skill
        for skill in vacancy_skills
        if skill.casefold() not in normalized_candidate
    ]

    return {
        "detected_skills": vacancy_skills,
        "matched_skills": matched,
        "unmatched_skills": unmatched,
        "matched_count": len(matched),
    }

def calculate_skill_overlap(candidate_skills, vacancy_skills) -> float:
    """Calculate the proportion of detected vacancy skills
    covered by the candidate.
    """

    candidate = {
        skill.strip().casefold()
        for skill in candidate_skills
        if skill.strip()
    }

    required = {
        skill.strip().casefold()
        for skill in vacancy_skills
        if skill.strip()
    }

    if not required:
        return 0.0

    return len(candidate & required) / len(required)
