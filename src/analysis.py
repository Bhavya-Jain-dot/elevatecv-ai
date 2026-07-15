"""Scoring, LLM orchestration, resume comparison, and FAISS-backed chat."""

from __future__ import annotations

import json
import re
from typing import Any

from src.models import AnalysisResult, ScoreBreakdown
from src.providers import LLMConfig, get_chat_model, get_embeddings
from src.text_utils import (
    count_achievement_signals,
    extract_skills,
    has_contact_details,
    has_section,
    matched_and_missing,
)


def _truncate(value: str, maximum: int = 14000) -> str:
    return value[:maximum] + ("\n[truncated]" if len(value) > maximum else "")


def _message_text(content: Any) -> str:
    """Extract readable text from provider-specific LangChain message content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text", "")
                if text:
                    parts.append(str(text))
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    if isinstance(content, dict) and content.get("text"):
        return str(content["text"]).strip()
    return str(content).strip()


def calculate_scorecard(
    resume_text: str, job_description: str, resume_name: str
) -> AnalysisResult:
    """Produce an explainable baseline score that never needs an API key."""
    matched, missing = matched_and_missing(resume_text, job_description)
    job_term_count = len(matched) + len(missing)
    coverage = len(matched) / job_term_count if job_term_count else 0.0

    structure_sections = ["Experience", "Education", "Skills"]
    structure_score = sum(
        4 for section in structure_sections if has_section(resume_text, section)
    )
    contact_score = 8 if has_contact_details(resume_text) else 3
    achievements = count_achievement_signals(resume_text)
    achievement_score = 10 if achievements >= 3 else 6 if achievements else 2
    word_count = len(resume_text.split())
    readability_score = 10 if 300 <= word_count <= 1800 else 6 if word_count >= 150 else 3

    breakdown = ScoreBreakdown(
        keyword_alignment=round(60 * coverage),
        resume_structure=structure_score,
        contact_completeness=contact_score,
        achievements=achievement_score,
        readability=readability_score,
    )
    skills = extract_skills(resume_text)
    default_gaps = [
        {
            "skill": keyword,
            "priority": "High" if index < 5 else "Medium",
            "why_it_matters": "This term appears in the job description but not in the resume.",
        }
        for index, keyword in enumerate(missing[:8])
    ]

    feedback = []
    if not has_contact_details(resume_text):
        feedback.append("Add a visible email address and phone number in the header.")
    if structure_score < 12:
        feedback.append("Use clear Experience, Education, and Skills section headings.")
    if achievements < 3:
        feedback.append("Quantify impact with metrics such as time saved, revenue, scale, or percentages.")
    if coverage < 0.6:
        feedback.append("Mirror relevant job-description terminology where it truthfully reflects your experience.")
    if not feedback:
        feedback.append("The resume has a solid baseline structure; focus on tailoring achievements to this role.")

    summary = (
        f"The resume currently matches {len(matched)} of {job_term_count} identifiable "
        "job-description keywords. Use the improvement plan to make evidence for the target role clearer."
    )
    return AnalysisResult(
        resume_name=resume_name,
        ats_score=breakdown.total,
        jd_match_percent=round(coverage * 100),
        score_breakdown=breakdown,
        matched_keywords=matched,
        missing_keywords=missing,
        identified_skills=skills,
        skill_gaps=default_gaps,
        summary=summary,
        strengths=[
            "Relevant skills found: " + ", ".join(skills[:5])
            if skills
            else "A readable PDF was successfully parsed.",
            f"{achievements} quantified achievement signal(s) were detected.",
        ],
        improvements=[
            {
                "priority": "High" if index == 0 else "Medium",
                "recommendation": item,
                "example": "Rewrite a responsibility as action + scope + measurable outcome.",
            }
            for index, item in enumerate(feedback)
        ],
        interview_questions=[
            {
                "question": f"Tell me about a project where you used {skill}.",
                "focus": "Use STAR: situation, task, action, and result.",
            }
            for skill in (skills[:4] or ["a relevant skill from your background"])
        ],
        ats_feedback=feedback,
    )


def _json_from_response(content: Any) -> dict[str, Any]:
    raw = _message_text(content)
    fence = chr(96) * 3
    if raw.startswith(fence):
        raw = raw.split("\n", 1)[-1]
    if raw.endswith(fence):
        raw = raw[:-3].rstrip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError("The model did not return a JSON object.")
    return json.loads(match.group(0))


def _string_list(value: Any, limit: int = 10) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()][:limit]


def _object_list(value: Any, keys: tuple[str, ...], limit: int = 10) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    items: list[dict[str, str]] = []
    for item in value[:limit]:
        if isinstance(item, dict):
            items.append({key: str(item.get(key, "")).strip() for key in keys})
    return items


def enrich_with_ai(
    baseline: AnalysisResult, resume_text: str, job_description: str, config: LLMConfig
) -> AnalysisResult:
    """Use the selected LLM for coaching while retaining deterministic scores."""
    llm = get_chat_model(config)
    if llm is None:
        baseline.llm_note = "Add an API key to generate AI coaching. The score is still available."
        return baseline

    prompt = f"""You are a precise resume coach and ATS analyst.
Analyze the resume only against the job description. Never invent experience, degrees, skills, metrics,
or personal details. Suggestions must be truthful and action-oriented.

Return only valid JSON with this exact schema:
{{
  "summary": "2-4 sentence assessment",
  "strengths": ["specific strength"],
  "skill_gaps": [{{"skill": "skill", "priority": "High|Medium|Low", "why_it_matters": "short reason"}}],
  "missing_keywords": ["term from JD not shown in resume"],
  "improvements": [{{"priority": "High|Medium|Low", "recommendation": "specific change", "example": "safe example wording"}}],
  "interview_questions": [{{"question": "question", "focus": "what the interviewer is evaluating"}}],
  "ats_feedback": ["concise ATS recommendation"]
}}

Resume:
---
{_truncate(resume_text)}
---

Job description:
---
{_truncate(job_description, 10000)}
---"""
    try:
        payload = _json_from_response(llm.invoke(prompt).content)
        baseline.summary = str(payload.get("summary") or baseline.summary).strip()
        baseline.strengths = _string_list(payload.get("strengths")) or baseline.strengths
        baseline.skill_gaps = _object_list(
            payload.get("skill_gaps"), ("skill", "priority", "why_it_matters")
        ) or baseline.skill_gaps
        ai_missing = _string_list(payload.get("missing_keywords"))
        if ai_missing:
            baseline.missing_keywords = ai_missing
        baseline.improvements = _object_list(
            payload.get("improvements"), ("priority", "recommendation", "example")
        ) or baseline.improvements
        baseline.interview_questions = _object_list(
            payload.get("interview_questions"), ("question", "focus")
        ) or baseline.interview_questions
        baseline.ats_feedback = _string_list(payload.get("ats_feedback")) or baseline.ats_feedback
        baseline.llm_note = "AI coaching generated with the selected provider."
    except Exception as exc:
        baseline.llm_note = (
            "AI coaching could not be generated, so the report uses transparent rule-based guidance. "
            f"Details: {str(exc)[:160]}"
        )
    return baseline


def analyze_resume(
    resume_text: str, job_description: str, resume_name: str, config: LLMConfig
) -> AnalysisResult:
    return enrich_with_ai(
        calculate_scorecard(resume_text, job_description, resume_name),
        resume_text,
        job_description,
        config,
    )


def compare_resumes(
    resumes: list[tuple[str, str]], job_description: str
) -> list[AnalysisResult]:
    """Fast, like-for-like comparison using the same explainable scoring rules."""
    return sorted(
        [calculate_scorecard(text, job_description, name) for name, text in resumes],
        key=lambda result: (result.ats_score, result.jd_match_percent),
        reverse=True,
    )


def generate_cover_letter(
    resume_text: str,
    job_description: str,
    config: LLMConfig,
    tone: str = "Professional and confident",
    company_name: str = "the hiring team",
) -> str:
    llm = get_chat_model(config)
    if llm is None:
        raise ValueError("Add an API key in the sidebar before generating a cover letter.")
    prompt = f"""Write a concise cover letter (250-350 words) to {company_name}.
Tone: {tone}. Use only facts supported by the resume. Do not invent metrics or experience.
Address the role's most relevant needs, use a natural opening and closing, and do not add placeholders.

Resume:
{_truncate(resume_text, 12000)}

Job description:
{_truncate(job_description, 8000)}"""
    return _message_text(llm.invoke(prompt).content)


def build_resume_vector_store(resume_text: str, config: LLMConfig):
    """Build an in-memory FAISS index from the active resume."""
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=160)
    documents = [
        Document(page_content=chunk, metadata={"source": "active resume"})
        for chunk in splitter.split_text(resume_text)
    ]
    if not documents:
        raise ValueError("There was not enough resume text to index.")
    return FAISS.from_documents(documents, get_embeddings(config))


def answer_resume_question(
    vector_store: Any,
    question: str,
    job_description: str,
    config: LLMConfig,
) -> tuple[str, list[str]]:
    """Answer strictly from retrieved resume evidence."""
    llm = get_chat_model(config)
    if llm is None:
        raise ValueError("Add an API key in the sidebar before using Resume Chat.")
    documents = vector_store.similarity_search(question, k=4)
    context = "\n\n".join(document.page_content for document in documents)
    prompt = f"""You are Resume Chat.
For factual questions about the candidate, answer only using the resume context below. If the
answer is not supported, clearly say that it is not stated in the resume.
For hypothetical questions or general career advice, give concise practical guidance, clearly
state that it is general advice, and never imply that an unlisted project, skill, metric, or
achievement already appears in the resume.
You may use the job description only to explain relevance, not to invent candidate facts.
When using resume evidence, cite which evidence supports the answer.

Resume context:
---
{context}
---
Job description:
---
{_truncate(job_description, 4000)}
---
Question: {question}"""
    answer = _message_text(llm.invoke(prompt).content)
    sources = [document.page_content.replace("\n", " ")[:220] for document in documents]
    return answer, sources
