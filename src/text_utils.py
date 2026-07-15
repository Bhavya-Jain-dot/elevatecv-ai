"""PDF extraction and lightweight, explainable keyword analysis."""

from __future__ import annotations

import io
import re
from collections.abc import Iterable

from pypdf import PdfReader


KNOWN_SKILLS = [
    "Python", "Java", "C++", "C#", "JavaScript", "TypeScript", "SQL", "HTML",
    "CSS", "React", "Angular", "Vue", "Next.js", "Node.js", "Django", "Flask",
    "FastAPI", "Spring Boot", ".NET", "AWS", "Azure", "Google Cloud", "GCP",
    "Docker", "Kubernetes", "Terraform", "Jenkins", "Git", "GitHub", "GitLab",
    "CI/CD", "Linux", "REST API", "GraphQL", "Microservices", "PostgreSQL",
    "MySQL", "MongoDB", "Redis", "Oracle", "Snowflake", "Databricks", "Power BI",
    "Tableau", "Excel", "Pandas", "NumPy", "Scikit-learn", "TensorFlow", "PyTorch",
    "Machine Learning", "Deep Learning", "NLP", "LLM", "LangChain", "OpenAI",
    "Gemini", "Streamlit", "FAISS", "ChromaDB", "Data Analysis", "Data Engineering",
    "Data Visualization", "ETL", "Airflow", "Kafka", "Spark", "Hadoop", "Agile",
    "Scrum", "JIRA", "Project Management", "Product Management",
    "Stakeholder Management", "Communication", "Leadership", "Problem Solving",
    "Customer Success", "Salesforce", "Figma", "UX Research", "UI/UX",
    "Cybersecurity", "Network Security", "DevOps", "MLOps",
]

COMMON_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "our", "that", "the", "this", "to", "with", "you",
    "your", "will", "we", "who", "have", "has", "role", "team", "work", "working",
    "years", "year", "candidate", "experience", "required", "preferred",
    "responsibilities", "qualifications", "ability", "skills", "knowledge",
}


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extract text from a PDF upload and fail with a useful validation message."""
    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError("The file could not be read as a PDF.") from exc
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("The PDF is password protected and cannot be analyzed.") from exc
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = clean_text("\n".join(page for page in pages if page))
    if len(text) < 40:
        raise ValueError(
            "No usable text was found. Upload a text-based PDF; scanned resumes need OCR first."
        )
    return text


def clean_text(value: str) -> str:
    value = value.replace("\x00", " ")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def normalise(value: str) -> str:
    return re.sub(r"[^a-z0-9+#.]+", " ", value.lower()).strip()


def contains_term(text: str, term: str) -> bool:
    """Match phrases safely while still supporting skills such as C++ and .NET."""
    compact_text = normalise(text)
    compact_term = normalise(term)
    return bool(compact_term) and re.search(
        rf"(?<![a-z0-9]){re.escape(compact_term)}(?![a-z0-9])", compact_text
    ) is not None


def unique_casefold(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = normalise(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def extract_skills(text: str) -> list[str]:
    return [skill for skill in KNOWN_SKILLS if contains_term(text, skill)]


def _extract_acronyms(text: str) -> list[str]:
    acronyms = re.findall(r"\b[A-Z][A-Z0-9+#.-]{1,}\b", text)
    return [
        item for item in acronyms
        if item.lower() not in COMMON_STOPWORDS and len(item) <= 15
    ]


def extract_job_keywords(job_description: str, limit: int = 40) -> list[str]:
    """Extract practical ATS terms without treating every sentence word as a keyword."""
    skills = extract_skills(job_description)
    acronyms = _extract_acronyms(job_description)
    explicit_phrases = re.findall(
        r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b", job_description
    )
    phrases = [
        phrase for phrase in explicit_phrases
        if not any(word.lower() in COMMON_STOPWORDS for word in phrase.split())
    ]
    return unique_casefold([*skills, *acronyms, *phrases])[:limit]


def matched_and_missing(resume_text: str, job_description: str) -> tuple[list[str], list[str]]:
    job_terms = extract_job_keywords(job_description)
    matched = [term for term in job_terms if contains_term(resume_text, term)]
    missing = [term for term in job_terms if not contains_term(resume_text, term)]
    return matched, missing


def has_section(text: str, section_name: str) -> bool:
    return bool(
        re.search(
            rf"(?im)^\s*{re.escape(section_name)}\s*:?\s*$|"
            rf"\b{re.escape(section_name)}\b",
            text,
        )
    )


def count_achievement_signals(text: str) -> int:
    bullet_lines = re.findall(r"(?m)^[\-\u2022*].+$", text)
    quantified = sum(1 for line in bullet_lines if re.search(r"\d+[%+x]?", line))
    return quantified or len(re.findall(r"\b\d+(?:\.\d+)?\s*%", text))


def has_contact_details(text: str) -> bool:
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    phone = re.search(r"(?:\+\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{6,10}", text)
    return bool(email and phone)

