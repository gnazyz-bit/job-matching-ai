from __future__ import annotations

import re

from job_matching.ml.features import safe_text


def create_cover_letter(resume, vacancy, matched_skills):
    """Generate a short cover letter in the vacancy's language."""
    company = safe_text(vacancy.get("company")).strip()
    title = vacancy["title"]
    name = (resume.get("name") or "").strip()
    skills = ", ".join(matched_skills.split(", ")[:3])
    text = (
        safe_text(vacancy.get("description")).strip()
        or safe_text(title)
    ).lower()

    latin_letters = len(re.findall(r"[a-z]", text))
    cyrillic_letters = len(re.findall(r"[а-яёәғқңөүұһі]", text))

    if cyrillic_letters > latin_letters and re.search(r"[әғқңөүұһі]", text):
        greeting = f"Сәлеметсіздер ме, {company} компаниясының іріктеу тобы!" if company else "Сәлеметсіздер ме!"
        application = f"«{title}» лауазымына өз кандидатурамды ұсынамын."
        evidence = f"Осы лауазымға қатысты дағдыларым: {skills}."
        closing = "Өтінімімді қарастырғандарыңызға рақмет."
        signoff = "Құрметпен,"
        name = name or "[Аты-жөніңіз]"
    elif cyrillic_letters > latin_letters:
        greeting = f"Здравствуйте, команда по подбору персонала {company}!" if company else "Здравствуйте!"
        application = f"Хочу откликнуться на вакансию «{title}»."
        evidence = f"Мои навыки, полезные для этой позиции: {skills}."
        closing = "Спасибо, что рассмотрели мой отклик."
        signoff = "С уважением,"
        name = name or "[Ваше имя]"
    else:
        greeting = f"Dear Hiring Team at {company}," if company else "Dear Hiring Team,"
        application = f"I am applying for the {title} position."
        evidence = f"My relevant skills include {skills}."
        closing = "Thank you for considering my application."
        signoff = "Best regards,"
        name = name or "[Your name]"

    sentences = [application]
    if skills:
        sentences.append(evidence)
    sentences.append(closing)
    return f"{greeting}\n\n{' '.join(sentences)}\n\n{signoff}\n{name}"