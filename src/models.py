"""Data structures shared by the resume analyzer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ScoreBreakdown:
    keyword_alignment: int = 0
    resume_structure: int = 0
    contact_completeness: int = 0
    achievements: int = 0
    readability: int = 0

    @property
    def total(self) -> int:
        return min(
            100,
            self.keyword_alignment
            + self.resume_structure
            + self.contact_completeness
            + self.achievements
            + self.readability,
        )

    def to_dict(self) -> dict[str, int]:
        data = asdict(self)
        data["total"] = self.total
        return data


@dataclass
class AnalysisResult:
    resume_name: str
    ats_score: int
    jd_match_percent: int
    score_breakdown: ScoreBreakdown
    matched_keywords: list[str] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)
    identified_skills: list[str] = field(default_factory=list)
    skill_gaps: list[dict[str, str]] = field(default_factory=list)
    summary: str = ""
    strengths: list[str] = field(default_factory=list)
    improvements: list[dict[str, str]] = field(default_factory=list)
    interview_questions: list[dict[str, str]] = field(default_factory=list)
    ats_feedback: list[str] = field(default_factory=list)
    llm_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["score_breakdown"] = self.score_breakdown.to_dict()
        return data

