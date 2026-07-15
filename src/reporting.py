"""Professional, printable report generation with ReportLab."""

from __future__ import annotations

import html
import io
from datetime import date

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.models import AnalysisResult


NAVY = colors.HexColor("#152238")
BLUE = colors.HexColor("#2563EB")
PALE_BLUE = colors.HexColor("#EFF6FF")
SLATE = colors.HexColor("#475569")
LIGHT = colors.HexColor("#E2E8F0")


def _safe(value: object) -> str:
    return html.escape(str(value or "")).replace("\n", "<br/>")


def _header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LIGHT)
    canvas.line(
        doc.leftMargin,
        A4[1] - 1.35 * cm,
        A4[0] - doc.rightMargin,
        A4[1] - 1.35 * cm,
    )
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)
    canvas.drawString(doc.leftMargin, 0.85 * cm, "ElevateCV AI - Confidential candidate report")
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.85 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _bullet_list(items: list[str], styles, empty: str = "No items identified.") -> list:
    if not items:
        return [Paragraph(empty, styles["Body"])]
    return [
        Paragraph(f"- {_safe(item)}", styles["Body"])
        for item in items
        if str(item).strip()
    ]


def _section_title(title: str, styles) -> list:
    return [Spacer(1, 10), Paragraph(title, styles["Heading2"]), Spacer(1, 3)]


def build_analysis_report(result: AnalysisResult) -> bytes:
    """Return a well-formatted PDF as bytes for Streamlit's download button."""
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.65 * cm,
        leftMargin=1.65 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.5 * cm,
        title=f"Resume Analysis - {result.resume_name}",
        author="ElevateCV AI",
    )
    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            textColor=NAVY,
            leading=27,
            spaceAfter=4,
        ),
        "SubTitle": ParagraphStyle(
            "SubTitle",
            parent=base["Normal"],
            fontSize=9,
            textColor=SLATE,
            leading=13,
        ),
        "Heading2": ParagraphStyle(
            "Section",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=NAVY,
            spaceBefore=2,
            spaceAfter=3,
        ),
        "Body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=4,
        ),
        "Small": ParagraphStyle(
            "ReportSmall",
            parent=base["BodyText"],
            fontSize=8.5,
            leading=12,
            textColor=SLATE,
        ),
        "Score": ParagraphStyle(
            "Score",
            parent=base["Normal"],
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=25,
            textColor=BLUE,
        ),
        "Metric": ParagraphStyle(
            "Metric",
            parent=base["Normal"],
            alignment=TA_CENTER,
            fontSize=8.5,
            leading=12,
            textColor=SLATE,
        ),
    }

    story = [
        Paragraph("ElevateCV AI - Resume Analysis Report", styles["Title"]),
        Paragraph(
            f"<b>Candidate file:</b> {_safe(result.resume_name)} &nbsp;&nbsp; "
            f"<b>Generated:</b> {date.today().isoformat()}",
            styles["SubTitle"],
        ),
        Spacer(1, 12),
    ]

    metrics = [
        [
            Paragraph(str(result.ats_score), styles["Score"]),
            Paragraph(str(result.jd_match_percent) + "%", styles["Score"]),
        ],
        [
            Paragraph("ATS score", styles["Metric"]),
            Paragraph("JD match", styles["Metric"]),
        ],
    ]
    score_table = Table(metrics, colWidths=[8.25 * cm, 8.25 * cm])
    score_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE_BLUE),
                ("BOX", (0, 0), (-1, -1), 0.5, LIGHT),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, LIGHT),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([score_table, Spacer(1, 6)])

    story.extend(_section_title("Executive summary", styles))
    story.append(Paragraph(_safe(result.summary), styles["Body"]))

    story.extend(_section_title("Score breakdown", styles))
    breakdown_rows = [["Category", "Score"]]
    labels = {
        "keyword_alignment": "Keyword alignment",
        "resume_structure": "Resume structure",
        "contact_completeness": "Contact completeness",
        "achievements": "Quantified achievements",
        "readability": "Readability",
    }
    for key, value in result.score_breakdown.to_dict().items():
        if key != "total":
            breakdown_rows.append([labels[key], str(value)])
    score_breakdown = Table(breakdown_rows, colWidths=[13.8 * cm, 2.7 * cm])
    score_breakdown.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, LIGHT),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F8FAFC")],
                ),
                ("ALIGN", (1, 1), (1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(score_breakdown)

    story.extend(_section_title("Matching keywords", styles))
    story.extend(
        _bullet_list(result.matched_keywords, styles, "No direct keyword matches were detected.")
    )
    story.extend(_section_title("Missing keywords", styles))
    story.extend(
        _bullet_list(result.missing_keywords, styles, "No missing keywords were identified.")
    )

    story.extend(_section_title("Top strengths", styles))
    story.extend(_bullet_list(result.strengths, styles))
    story.extend(_section_title("Skill gaps", styles))
    if result.skill_gaps:
        colors_by_priority = {"High": "#B91C1C", "Medium": "#B45309", "Low": "#15803D"}
        for gap in result.skill_gaps:
            priority = gap.get("priority", "Medium")
            priority_color = colors_by_priority.get(priority, "#B45309")
            story.append(
                Paragraph(
                    f"<font color='{priority_color}'><b>{_safe(priority)}:</b></font> "
                    f"<b>{_safe(gap.get('skill', 'Skill'))}</b> - "
                    f"{_safe(gap.get('why_it_matters', ''))}",
                    styles["Body"],
                )
            )
    else:
        story.append(Paragraph("No high-confidence skill gaps were identified.", styles["Body"]))

    story.extend(_section_title("Resume improvement plan", styles))
    for improvement in result.improvements:
        block = [
            Paragraph(
                f"<b>{_safe(improvement.get('priority', 'Medium'))} priority:</b> "
                f"{_safe(improvement.get('recommendation', ''))}",
                styles["Body"],
            ),
            Paragraph(
                f"<i>Example:</i> {_safe(improvement.get('example', ''))}",
                styles["Small"],
            ),
            Spacer(1, 3),
        ]
        story.append(KeepTogether(block))

    story.extend(_section_title("Interview preparation", styles))
    for index, question in enumerate(result.interview_questions, start=1):
        story.append(
            Paragraph(
                f"<b>{index}. {_safe(question.get('question', ''))}</b><br/>"
                f"<i>Focus:</i> {_safe(question.get('focus', ''))}",
                styles["Body"],
            )
        )

    story.extend(_section_title("ATS checks", styles))
    story.extend(_bullet_list(result.ats_feedback, styles))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Important: This report provides decision support, not a hiring decision. "
            "Review all recommendations for accuracy before editing a resume.",
            styles["Small"],
        )
    )
    document.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return buffer.getvalue()
