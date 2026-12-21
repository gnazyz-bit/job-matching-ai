# Job Matching AI

An educational Python project that matches structured candidate resumes with job vacancies, ranks potentially relevant positions, explains matches, suggests resume improvements, and generates a short vacancy-specific cover letter.

**Status:** Internship submission — functional educational prototype. The project uses a saved snapshot from the [Himalayas API](https://himalayas.app/jobs/api).

**Verified results (December 21, 2026):** 166 passing automated tests; 1,000 vacancies; 31 synthetic training profiles; 31,000 candidate–vacancy pairs; zero overlap of exact vacancy-content groups between training and test sets.

> Model scores are ranking signals, not verified suitability percentages or probabilities of being hired. This project is not a validated hiring-decision system.

## 1. Objectives and capabilities

The project demonstrates vacancy retrieval and preprocessing, comparative feature engineering, supervised classification, and an end-to-end recommendation workflow. It provides three user-facing outputs: ranked recommendations with explanations, resume improvement suggestions, and a short cover letter for a selected vacancy.

| Component | Implementation |
| --- | --- |
| Vacancy ingestion | Himalayas API, cursor pagination, response validation and HTML-to-text transformation |
| Candidate input | JSON resumes validated using Pydantic |
| Baseline | TF-IDF title similarity and manually weighted matching rules |
| ML model | Logistic Regression trained on weak rule-based labels |
| Training and inference | Separate CLI entry points; persisted classifier and fitted vectorizer |
| Shared matching logic | Skill overlap and experience compatibility reused by both approaches |
| Eligibility | Country restrictions and vacancy expiration; additional ML minimum-experience and role logic |
| Evaluation | Grouped vacancy holdout and a separate AI-assisted ranking comparison |
| Outputs | Ranked vacancies, explanations, resume suggestions and template-based cover letter |
| Testing | 166 passing automated tests |

## 2. Data and candidate profiles

The reported experiments use a fixed snapshot of 1,000 vacancies, not the entire live Himalayas catalog.

| Path | Purpose |
| --- | --- |
| `data/raw/himalayas/vacancies.json` | Raw API snapshot |
| `data/processed/himalayas_vacancies.csv` | Processed vacancy dataset |
| `data/samples/synthetic_resumes.json` | 31 synthetic training profiles |
| `data/samples/resume_data_analyst.json` | Junior Data Analyst example |
| `data/samples/resume_cook.json` | Cook example |
| `data/samples/resume_project_manager.json` | Project Manager example |
| `data/samples/resume_full_stack_developer.json` | Full Stack Developer example |

Vacancy records include identifiers, titles, descriptions, companies, seniority, salary information, location restrictions, publication and expiration timestamps, and URLs. Missing or incomplete metadata is possible. Remote work does not imply worldwide eligibility.

Resume fields include name, target position, skills, experience, education, expected salary, salary currency and optional country. Education can be stored but is not explicitly matched as an ML feature.

## 3. Matching approaches

### 3.1. Rule-based baseline

Implementation: `src/job_matching/services/himalayas_matching_service.py`.

The baseline fits TF-IDF on the candidate title and the available vacancy titles, computes cosine similarity, and combines title similarity, skill overlap and seniority compatibility with manually selected weights. Role overlap modifies the combined score:

```text
base_score = 0.45 * title_score + 0.35 * skill_score + 0.20 * seniority_score
match_score = base_score * (0.30 + 0.70 * role_score)
```

The baseline remains available separately from the main ML CLI. It uses shared skill, experience and eligibility functions. It does not learn its scoring weights from labeled examples.

### 3.2. Logistic Regression

Implementation: `src/job_matching/ml/features.py` and `src/job_matching/ml/training.py`.

| Feature | Interpretation |
| --- | --- |
| `title_similarity` | Cosine similarity between normalized titles using the fitted TF-IDF vectorizer |
| `role_overlap` | Professional role similarity based on title tokens and phrase matching |
| `skill_overlap` | Fraction of detected vacancy skills covered by the candidate |
| `experience_fit` | Approximate compatibility with vacancy seniority |
| `salary_fit` | Compatibility with the advertised salary range when comparable |
| `salary_known` | Indicator that salary comparison is possible |

The classifier uses balanced class weights and a fixed random seed (42). Salary comparisons require compatible currencies and supported periods; missing or incompatible salary information receives a neutral fit signal and a missing-information indicator.

The TF-IDF vectorizer uses English stop words and word unigrams and bigrams. It is fitted only during training on training vacancy titles and the synthetic training profile titles. Inference uses the saved vectorizer's `transform()` method without refitting. Title normalization handles Fullstack, Full-Stack and Full Stack variants.

### 3.3. Shared skill and experience logic

Both approaches reuse the common matching modules in `src/job_matching/matching/`.

Skill overlap is calculated as the number of matched distinct skills divided by the number of distinct detected vacancy skills. Extra candidate skills do not reduce the overlap score. Matching normalizes case and surrounding whitespace; no detected vacancy skills produces a score of zero. Skill mentions are approximate signals and may include preferences rather than mandatory requirements.

Experience compatibility uses shared seniority parsing and scoring. Missing experience or unknown seniority is handled as uncertainty rather than an automatic match or rejection. The main ML workflow additionally checks explicit numeric minimum experience requirements in English vacancy descriptions when the candidate's experience is known.

### 3.4. Eligibility and recommendation pipeline

Both approaches use the shared vacancy eligibility module to exclude explicitly expired vacancies and vacancies with incompatible country restrictions when the candidate's country is known. Missing or unparseable eligibility information is retained as unknown, not treated as confirmed eligibility.

The ML pipeline separates loading, filtering, feature extraction and scoring, minimum-experience checks, ranking, report generation and output saving. It applies role and experience-related post-processing before returning recommendations. Therefore the main workflow is a classifier plus business rules, not a pure probability-based ranker.

The report includes recommendations, match explanations, resume improvement suggestions, and a short cover letter for a selected vacancy when recommendations exist. Letters are template-based, use the candidate's name, and support English, Russian and Kazakh. Review generated text before use.

## 4. Training and evaluation

### 4.1. Leakage-aware data separation

Vacancies are split before feature extraction and TF-IDF fitting using `GroupShuffleSplit`, with exact `(title, description)` content groups kept together. This prevents identical vacancy content from crossing the train/test boundary even when source IDs or locations differ. No vacancy records are removed.

| Parameter | Value |
| --- | ---: |
| Total vacancies | 1,000 |
| Unique content groups | 975 |
| Training groups | 780 |
| Test groups | 195 |
| Training vacancies | 802 |
| Test vacancies | 198 |
| Synthetic training profiles | 31 |
| Training pairs | 24,862 |
| Test pairs | 6,138 |
| Total pairs | 31,000 |
| Exact content overlap | 0 |
| Source ID overlap | 0 |
| Group test fraction | 0.20 |
| Random state | 42 |

The previous row-level split had seven overlapping exact content groups. The updated split eliminates this observed overlap and preserves all 1,000 records. The 80/20 ratio applies to content groups, so vacancy counts are 80.2% and 19.8%.

Training pairs retain `source_vacancy_id` for traceability. `vacancy_id` remains a local positional index within a split, and `profile_id` identifies the position in the training profile list. Source IDs are assigned before splitting; missing ID columns receive generated row identifiers, while missing, blank or duplicate values in an existing ID column are rejected. IDs are not model features.

### 4.2. Weak labeling rules

The training targets are generated from explicit heuristics, not actual recruiter decisions. A pair is labeled positive when all of the following conditions hold:

```text
role_overlap >= 0.50
AND (title_similarity >= 0.27 OR skill_overlap >= 0.20)
AND experience_fit >= 0.38
```

Other pairs receive label 0. This approach provides a transparent training target for an educational experiment, but does not establish real-world suitability.

### 4.3. Held-out classification results

Final training run on December 21, 2026:

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.00 | 0.99 | 1.00 | 6,100 |
| 1 | 0.49 | 0.95 | 0.65 | 38 |
| Macro average | 0.75 | 0.97 | 0.82 | 6,138 |
| Weighted average | 1.00 | 0.99 | 0.99 | 6,138 |

Reported accuracy: **0.99**. Values are rounded as in `models/evaluation.txt`.

Only 38 of 6,138 evaluation pairs are positive (approximately 0.62%). An always-negative classifier would achieve approximately 99.38% accuracy; therefore accuracy alone is not informative. Positive-class precision, recall and F1 are more useful for interpreting agreement with the weak labels.

The earlier model reported positive-class precision 0.58, recall 0.90 and F1 0.70. After grouped splitting, F1 is 0.65. The test composition changed, so these figures are descriptive and do not isolate the effect of leakage prevention.

### 4.4. Baseline versus Logistic Regression

A separate ranking experiment evaluates 20 candidate–vacancy pairs from the held-out vacancy set: ten selected vacancies for each of two synthetic profiles. The script verifies held-out source IDs against the saved training pairs.

| Candidate | Experience | Skills |
| --- | --- | --- |
| Data Engineer | 5 years | Python, SQL, Spark, AWS, ETL, Databricks |
| Customer Service Representative | 3 years | Customer Service, CRM, Communication, Zendesk, English, Spanish, French |

Relevance grades were prepared with AI assistance from the vacancy descriptions and the synthetic candidate qualifications before running the comparison: 0 = not relevant, 1 = partially relevant, 2 = highly relevant. They are not independent recruiter annotations. Grades 1 and 2 count as relevant for Precision@5 and Recall@5; NDCG@5 uses graded relevance with exponential gain.

Both methods rank the same ten vacancies for each candidate. The baseline uses its existing heuristic score, and Logistic Regression uses the saved classifier's positive-class `predict_proba()` score. The ML pipeline's additional role and minimum-experience post-processing is intentionally omitted to compare ranking scores. Candidate country is unspecified, and the baseline eligibility check verifies that none of the selected vacancies are excluded at execution time.

| Candidate | Method | Precision@5 | Recall@5 | NDCG@5 |
| --- | --- | ---: | ---: | ---: |
| Data Engineer | Baseline | 0.4000 | 0.6667 | 0.4776 |
| Data Engineer | Logistic Regression | 0.4000 | 0.6667 | 0.4982 |
| Customer Service Representative | Baseline | 1.0000 | 0.6250 | 0.7995 |
| Customer Service Representative | Logistic Regression | 1.0000 | 0.6250 | 0.8152 |

**Mean across the two candidates:**

| Method | Precision@5 | Recall@5 | NDCG@5 |
| --- | ---: | ---: | ---: |
| Baseline | 0.7000 | 0.6458 | 0.6386 |
| Logistic Regression | 0.7000 | 0.6458 | 0.6567 |

Logistic Regression achieves the same Precision@5 and Recall@5 as the baseline, with a modest NDCG@5 improvement of 0.0181 (approximately 2.83% relative, using rounded reported values). Both candidates show a higher NDCG@5 under Logistic Regression. This is evidence of a small ranking improvement on these particular cases, not statistical evidence of general superiority.

Both algorithms rank a Senior Data Engineer vacancy first even though the candidate has five years of experience and the vacancy requires six or more. This illustrates why the main recommendation pipeline includes explicit experience checks. The comparison does not measure the effect of those additional checks.

Evaluation outputs:

- `data/evaluation/comparison_results.csv` — metrics by candidate and method.
- `data/evaluation/comparison_summary.csv` — mean metrics by method.
- `data/evaluation/comparison_rankings.csv` — ranked vacancies, source IDs, scores and relevance grades.

## 5. Running the project

### 5.1. Installation

Use Python and Git. Check `pyproject.toml` for the declared Python compatibility and dependencies. The reported final runs used Python 3.15.3 and scikit-learn 1.10.0. Use the scikit-learn version specified in `models/metadata.json` when loading the saved artifacts.

```bash
git clone https://github.com/gnazyz-bit/job-matching-ai.git
cd job-matching-ai
git checkout final-improvements
python -m venv .venv
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project and test dependency:

```bash
python -m pip install -e .
python -m pip install pytest
```

### 5.2. Fetch vacancy data (optional)

```bash
python scripts/fetch_himalayas.py
```

Fetching requires internet access and may change the vacancy snapshot. Do not overwrite the original evaluation snapshot when reproducing the reported comparison.

### 5.3. Train the model

Training is separate from inference. From the repository root:

```bash
python scripts/train_model.py --vacancies data/processed/himalayas_vacancies.csv --profiles data/samples/synthetic_resumes.json --model-dir models
```

Training saves the following files:

| File | Purpose |
| --- | --- |
| `models/classifier.joblib` | Fitted Logistic Regression classifier |
| `models/vectorizer.joblib` | Fitted TF-IDF vectorizer |
| `models/metadata.json` | Artifact version, feature schema, library version and training information |
| `models/evaluation.txt` | Held-out classification report |
| `models/training_pairs.csv` | Features, source IDs, labels and split membership; generated locally |

The saved classifier and vectorizer can be reused without retraining. The training-pair CSV is excluded from Git and is regenerated by the training command. Load joblib artifacts only from trusted sources.

### 5.4. Run inference

```bash
python scripts/run_job_matching.py --resume data/samples/resume_data_analyst.json --vacancies data/processed/himalayas_vacancies.csv --model-dir models --output data/processed/job_matching_results/data_analyst
```

The main CLI loads the existing model and fitted vectorizer. It does not train a new model for each resume. A compatible set of artifacts must exist before inference.

The output directory contains `ranked_vacancies.csv` and `recommendations_and_letter.txt`. Use `--chosen-rank` to choose a recommendation for the cover letter. See `python scripts/run_job_matching.py --help` for supported options.

### 5.5. Run the comparative experiment

Use the original vacancy snapshot and synthetic training profiles. If the generated training-pair CSV is missing, run the training command in Section 5.3 first.

```bash
python scripts/compare_models.py
```

The script loads the fitted artifacts, recreates the grouped split, checks the source ID sets, computes both rankings and writes the three evaluation CSV files. The selected cases are indexed against the original held-out snapshot, so preserve the dataset and its row order. If vacancies expire after the reported experiment, the current script may reject the evaluation pool; reproducing historical scores then requires a fixed historical eligibility snapshot or an explicit evaluation-date mechanism.

### 5.6. Call the baseline programmatically

The baseline can also be used directly from Python:

```python
import pandas as pd
from job_matching.data.resume_repository import ResumeRepository
from job_matching.services.himalayas_matching_service import match_himalayas_vacancies

resume = ResumeRepository().load("data/samples/resume_data_analyst.json")
vacancies = pd.read_csv("data/processed/himalayas_vacancies.csv")
ranked = match_himalayas_vacancies(resume, vacancies)
if ranked.empty:
    print("No eligible vacancies.")
else:
    print(ranked[["title", "company", "match_score"]].head(5))
```

The baseline score and classifier score have different definitions and must not be directly compared as calibrated probabilities.

## 6. Demo cases

Run the following commands to explore different candidate profiles without overwriting each other's outputs:

```bash
python scripts/run_job_matching.py --resume data/samples/resume_cook.json --model-dir models --output data/processed/job_matching_results/cook
python scripts/run_job_matching.py --resume data/samples/resume_project_manager.json --model-dir models --output data/processed/job_matching_results/project_manager
python scripts/run_job_matching.py --resume data/samples/resume_full_stack_developer.json --model-dir models --output data/processed/job_matching_results/full_stack
```

| Example | What to inspect |
| --- | --- |
| Junior Data Analyst | Country restrictions, junior-level suitability and minimum-experience checks |
| Cook | Handling of an unrelated profile and potentially empty recommendations |
| Project Manager | Role compatibility, experience requirements and report explanations |
| Full Stack Developer | Title spelling variants, skill matching and cover-letter signature |

Exact recommendation counts and top-ranked vacancies depend on the trained model, snapshot, candidate data and expiration time. Earlier demo counts are not presented as verified results for the final retrained model. Empty recommendations are a valid outcome; a vacancy-specific letter should not be generated when no suitable recommendation exists.

## 7. Project structure

```text
job-matching-ai/
├── archive/                         # Historical experiments
├── data/
│   ├── raw/himalayas/vacancies.json
│   ├── processed/himalayas_vacancies.csv
│   ├── samples/                    # Synthetic training and example resumes
│   └── evaluation/                 # Ranking comparison outputs
├── models/                         # Trained artifacts and evaluation report
├── scripts/
│   ├── fetch_himalayas.py
│   ├── train_model.py
│   ├── run_job_matching.py
│   └── compare_models.py
├── src/job_matching/
│   ├── config.py
│   ├── domain/models.py
│   ├── data/
│   │   ├── clients/himalayas_client.py
│   │   ├── himalayas_transformer.py
│   │   ├── repository.py
│   │   └── resume_repository.py
│   ├── matching/
│   │   ├── skills_matching.py
│   │   ├── experience_matching.py
│   │   └── vacancy_filters.py
│   ├── ml/
│   │   ├── features.py
│   │   ├── training.py
│   │   └── artifacts.py
│   └── services/
│       ├── himalayas_matching_service.py
│       ├── job_matching_pipeline.py
│       ├── recommendation_service.py
│       └── cover_letter_service.py
├── tests/
├── pyproject.toml
├── requirements.txt
└── README.md
```

Files under `archive/` are retained for historical context and may not be directly executable. The baseline remains in the active source tree.

## 8. Tests and mentor feedback

Run the complete automated suite:

```bash
python -m pytest -q
```

Last verified result after the engineering changes: **166 passed** (December 21, 2026), compared with 39 tests before the improvements. The comparison script was subsequently executed successfully; its ranking results are reported in Section 4.4.

| Review item | Implemented response |
| --- | --- |
| Separate training and inference | Dedicated training CLI and inference using saved artifacts |
| Reuse a fitted TF-IDF vectorizer | Persisted vectorizer; no inference-time refitting in the ML workflow |
| Correct skill overlap | Vacancy-skill coverage without penalizing additional candidate skills |
| Compare baseline and Logistic Regression | Same held-out cases, AI-assisted relevance grades, ranking metrics and saved outputs |
| Filter by location and expiration | Shared eligibility functions with explicit unknown states |
| Decompose the main pipeline | Separate loading, filtering, scoring, ranking, reporting and saving functions |
| Unify skill and experience logic | Common matching modules used by both approaches |
| Cover edge cases | Automated tests for missing inputs, filtering, artifacts, feature consistency, grouped splits and source IDs |

Additional improvements include prevention of exact duplicate-content leakage, source ID traceability and retraining on the corrected split.

## 9. Limitations and future work

- Weak rule-based targets measure agreement with heuristics rather than verified recruitment outcomes; class imbalance limits the usefulness of accuracy.
- The ranking experiment uses only two synthetic profiles and 20 deliberately selected pairs with AI-assisted annotations. Independent recruiter-reviewed labels and a larger, representative evaluation would be needed for stronger claims.
- Vacancy-content separation prevents exact duplicates from crossing the split, but near-duplicates may remain. The same synthetic profiles are used across training and classification evaluation, so candidate-level generalization is not established.
- The ranking comparison evaluates scores, not the full recommendation pipelines; baseline TF-IDF is fitted on the evaluation pool, whereas ML uses its saved training vocabulary. Additional ML post-processing is excluded, so the comparison does not isolate the effect of learned weights.
- Country matching uses metadata and does not establish work authorization, state-level eligibility or all employer restrictions. Missing information is not proof of eligibility. Expiration checks depend on execution time.
- Skill extraction, language requirements, role matching, seniority interpretation and numeric experience parsing are approximate. Explicit mandatory requirements may be missed. Education is not an explicit ML matching feature.
- Salary compatibility is limited to comparable currencies and supported pay periods. Scores may saturate and are not calibrated probabilities of employment.
- Resume advice and cover letters are template-based and require candidate review. They should not invent qualifications or replace an applicant's judgment.

Future work should prioritize independent relevance annotations, stronger requirement extraction and reproducible evaluation snapshots rather than unnecessary architectural complexity.

---

**Project scope:** an educational job recommendation prototype demonstrating API integration, feature engineering, supervised classification, evaluation and reproducible training/inference workflows. It is not intended for automated hiring decisions.
