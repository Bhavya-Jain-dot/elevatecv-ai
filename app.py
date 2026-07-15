"""Streamlit entry point for ElevateCV AI."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from src.analysis import (
    analyze_resume,
    answer_resume_question,
    build_resume_vector_store,
    compare_resumes,
    generate_cover_letter,
)
from src.models import AnalysisResult
from src.providers import LLMConfig
from src.reporting import build_analysis_report
from src.text_utils import extract_pdf_text


load_dotenv()

st.set_page_config(
    page_title="ElevateCV AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1200px; padding-top: 2rem;}
      .hero {padding: 1.75rem 1.9rem; border-radius: 18px; background: linear-gradient(120deg, #0f172a, #1d4ed8); color: white; margin-bottom: 1.4rem;}
      .hero h1 {margin: 0; font-size: 2.1rem;}
      .hero p {margin: .45rem 0 0; opacity: .92; font-size: 1.05rem;}
      .pill {display: inline-block; padding: .28rem .64rem; border-radius: 999px; background: #eff6ff; color: #1d4ed8; font-weight: 600; margin: .15rem .25rem .15rem 0;}
      .small-note {color: #64748b; font-size: .87rem;}
      [data-testid="stMetricValue"] {color: #1d4ed8;}
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults = {
        "analysis": None,
        "resume_text": "",
        "resume_name": "",
        "job_description": "",
        "vector_store": None,
        "vector_key": "",
        "chat_history": [],
        "comparison": [],
        "cover_letter": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_config() -> LLMConfig:
    with st.sidebar:
        st.header("AI settings")
        provider = st.selectbox("Provider", ["OpenAI", "Gemini"], key="provider")
        defaults = {
            "OpenAI": ("OPENAI_API_KEY", "gpt-5.6-luna"),
            "Gemini": ("GOOGLE_API_KEY", "gemini-3.1-flash-lite"),
        }
        env_key, default_model = defaults[provider]
        api_key = st.text_input(
            "API key",
            value=os.getenv(env_key, ""),
            type="password",
            help="Used only for this Streamlit session unless you set it in your local .env file.",
        )
        model = st.text_input("Model ID", value=default_model)
        st.caption("No key? You can still run the transparent rule-based ATS score.")
        st.divider()
        st.subheader("Privacy")
        st.caption(
            "Resume text is sent to the selected AI provider only when you request AI coaching, "
            "a cover letter, or Resume Chat. The FAISS index stays in memory."
        )
    return LLMConfig(provider=provider, api_key=api_key, model=model)


def show_result(result: AnalysisResult) -> None:
    score_col, match_col, keyword_col, gap_col = st.columns(4)
    score_col.metric("ATS score", f"{result.ats_score}/100")
    match_col.metric("JD matching", f"{result.jd_match_percent}%")
    keyword_col.metric("Keywords matched", len(result.matched_keywords))
    gap_col.metric(
        "Priority gaps", sum(gap.get("priority") == "High" for gap in result.skill_gaps)
    )
    st.progress(result.ats_score / 100, text="ATS readiness score")
    if result.llm_note:
        st.caption(result.llm_note)

    overview, gaps, improve, interview = st.tabs(
        ["Overview", "Skill gaps", "Improve resume", "Interview prep"]
    )
    with overview:
        st.subheader("Resume summary")
        st.write(result.summary)
        st.subheader("Strengths")
        for strength in result.strengths:
            st.markdown(f"- {strength}")

        st.subheader("Keyword alignment")
        left, right = st.columns(2)
        with left:
            st.caption("Matched")
            if result.matched_keywords:
                st.markdown(
                    "".join(
                        f'<span class="pill">{item}</span>' for item in result.matched_keywords
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.info("No direct keywords detected yet.")
        with right:
            st.caption("Missing or not evidenced")
            if result.missing_keywords:
                st.markdown(
                    "".join(
                        f'<span class="pill">{item}</span>' for item in result.missing_keywords
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.success("No high-confidence gaps detected.")

        st.subheader("Score breakdown")
        score_data = {
            label.replace("_", " ").title(): value
            for label, value in result.score_breakdown.to_dict().items()
            if label != "total"
        }
        st.bar_chart(score_data)

    with gaps:
        if result.skill_gaps:
            for gap in result.skill_gaps:
                badge = gap.get("priority", "Medium")
                st.markdown(f"#### {gap.get('skill', 'Skill')} - {badge} priority")
                st.write(gap.get("why_it_matters", ""))
                st.divider()
        else:
            st.success("No high-confidence skill gaps identified.")

    with improve:
        for item in result.improvements:
            st.markdown(
                f"**{item.get('priority', 'Medium')} priority - "
                f"{item.get('recommendation', '')}**"
            )
            if item.get("example"):
                st.caption(f"Example: {item['example']}")
            st.divider()
        st.subheader("ATS checks")
        for feedback in result.ats_feedback:
            st.markdown(f"- {feedback}")

    with interview:
        st.caption(
            "Practice with specific examples from your background. "
            "Never claim experience you do not have."
        )
        for index, item in enumerate(result.interview_questions, 1):
            with st.expander(f"{index}. {item.get('question', '')}"):
                st.write(f"Focus: {item.get('focus', '')}")


def render_cover_letter(config: LLMConfig) -> None:
    st.subheader("AI cover letter")
    first, second = st.columns(2)
    with first:
        company = st.text_input("Company or hiring team", value="the hiring team")
    with second:
        tone = st.selectbox(
            "Tone",
            ["Professional and confident", "Warm and enthusiastic", "Direct and concise"],
        )
    if st.button("Generate cover letter", use_container_width=True):
        try:
            with st.spinner("Drafting a truthful, tailored cover letter..."):
                st.session_state.cover_letter = generate_cover_letter(
                    st.session_state.resume_text,
                    st.session_state.job_description,
                    config,
                    tone,
                    company,
                )
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.cover_letter:
        st.text_area("Draft", st.session_state.cover_letter, height=340)
        st.download_button(
            "Download cover letter (.txt)",
            st.session_state.cover_letter,
            file_name="cover_letter.txt",
            mime="text/plain",
            use_container_width=True,
        )


def render_chat(config: LLMConfig) -> None:
    st.subheader("Resume Chat")
    st.caption(
        "Ask about evidence in this resume or request general career advice. "
        "Candidate facts are grounded in retrieved resume text."
    )
    if not config.is_configured:
        st.info("Add an API key in the sidebar to use Resume Chat.")
        return

    vector_key = (
        f"{st.session_state.resume_name}:{len(st.session_state.resume_text)}:"
        f"{config.provider}:{config.model}"
    )
    if st.session_state.vector_key != vector_key:
        try:
            with st.spinner("Indexing the resume for chat..."):
                st.session_state.vector_store = build_resume_vector_store(
                    st.session_state.resume_text, config
                )
                st.session_state.vector_key = vector_key
                st.session_state.chat_history = []
        except Exception as exc:
            st.error(f"Could not build the resume index: {exc}")
            return

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("sources"):
                with st.expander("Resume evidence"):
                    for source in message["sources"]:
                        st.caption(source)

    question = st.chat_input("e.g. Which project best demonstrates leadership?")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the resume..."):
                try:
                    answer, sources = answer_resume_question(
                        st.session_state.vector_store,
                        question,
                        st.session_state.job_description,
                        config,
                    )
                    st.write(answer)
                    with st.expander("Resume evidence"):
                        for source in sources:
                            st.caption(source)
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as exc:
                    st.error(str(exc))


def render_comparison(job_description: str) -> None:
    st.subheader("Multiple resume comparison")
    st.caption(
        "Compare versions of a resume against the same job description "
        "using consistent, explainable scoring."
    )
    uploads = st.file_uploader(
        "Upload two or more resume PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="comparison_uploads",
    )
    if st.button("Compare resumes", use_container_width=True):
        if not uploads or len(uploads) < 2:
            st.warning("Upload at least two PDF resumes to compare.")
        else:
            try:
                with st.spinner("Extracting and comparing resumes..."):
                    resumes = [
                        (file.name, extract_pdf_text(file.getvalue())) for file in uploads
                    ]
                    st.session_state.comparison = compare_resumes(resumes, job_description)
            except Exception as exc:
                st.error(f"Comparison could not run: {exc}")

    if st.session_state.comparison:
        rows = [
            {
                "Rank": index,
                "Resume": item.resume_name,
                "ATS score": item.ats_score,
                "JD match %": item.jd_match_percent,
                "Matched keywords": len(item.matched_keywords),
                "Missing keywords": len(item.missing_keywords),
            }
            for index, item in enumerate(st.session_state.comparison, 1)
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        winner = st.session_state.comparison[0]
        st.success(
            f"Best current match: {winner.resume_name} ({winner.ats_score}/100 ATS score, "
            f"{winner.jd_match_percent}% JD match)."
        )


def main() -> None:
    init_state()
    config = get_config()
    st.markdown(
        """
        <div class="hero">
          <h1>ElevateCV AI</h1>
          <p>Smart Resume Analysis, Smarter Applications.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_col, info_col = st.columns([1.45, 1])
    with input_col:
        resume_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
        job_description = st.text_area(
            "Paste the job description",
            value=st.session_state.job_description,
            height=260,
            placeholder=(
                "Paste the complete job description, responsibilities, and requirements here..."
            ),
        )
        jd_file = st.file_uploader(
            "Or upload a job description (PDF or TXT)",
            type=["pdf", "txt"],
            help="If you provide both, the uploaded job description is used for analysis.",
        )
        analyze_clicked = st.button("Analyze my resume", type="primary", use_container_width=True)
    with info_col:
        st.subheader("What you get")
        st.markdown(
            """
            - ATS score and JD matching %
            - Skills, keyword gaps, and improvements
            - Interview questions
            - Cover letter and resume chat
            - Downloadable PDF report
            """
        )
        st.markdown(
            "<p class='small-note'>Scores are guidance, not a hiring decision. "
            "Review every recommendation for accuracy.</p>",
            unsafe_allow_html=True,
        )

    if analyze_clicked:
        resolved_job_description = job_description.strip()
        if jd_file is not None:
            try:
                if jd_file.name.lower().endswith(".pdf"):
                    resolved_job_description = extract_pdf_text(jd_file.getvalue())
                else:
                    resolved_job_description = jd_file.getvalue().decode("utf-8", errors="replace").strip()
            except Exception as exc:
                st.error(f"The job description file could not be read: {exc}")
                resolved_job_description = ""

        if resume_file is None:
            st.error("Upload a resume PDF to begin.")
        elif len(resolved_job_description) < 80:
            st.error(
                "Paste or upload a fuller job description (at least 80 characters) "
                "for meaningful matching."
            )
        else:
            try:
                with st.spinner("Reading the resume and building your analysis..."):
                    resume_text = extract_pdf_text(resume_file.getvalue())
                    result = analyze_resume(
                        resume_text,
                        resolved_job_description,
                        resume_file.name,
                        config,
                    )
                st.session_state.analysis = result
                st.session_state.resume_text = resume_text
                st.session_state.resume_name = resume_file.name
                st.session_state.job_description = resolved_job_description
                st.session_state.vector_store = None
                st.session_state.vector_key = ""
                st.session_state.chat_history = []
                st.session_state.cover_letter = ""
            except Exception as exc:
                st.error(f"Analysis could not run: {exc}")

    result = st.session_state.analysis
    if result:
        st.divider()
        show_result(result)
        st.divider()
        action_tabs = st.tabs(
            ["Cover letter", "Resume Chat", "Compare resumes", "Download report"]
        )
        with action_tabs[0]:
            render_cover_letter(config)
        with action_tabs[1]:
            render_chat(config)
        with action_tabs[2]:
            render_comparison(st.session_state.job_description)
        with action_tabs[3]:
            st.subheader("Download analysis report")
            try:
                report_bytes = build_analysis_report(result)
                st.download_button(
                    "Download PDF report",
                    report_bytes,
                    file_name="resume_analysis_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"The PDF report could not be generated: {exc}")


if __name__ == "__main__":
    main()
