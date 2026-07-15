# ElevateCV AI

> Smart Resume Analysis, Smarter Applications.

A full Streamlit application that compares one or more PDF resumes to a job description. It creates an ATS-style score, highlights skill gaps and missing keywords, produces interview preparation, drafts a cover letter, answers questions grounded in the resume, and exports a polished PDF report.

## Features

- PDF resume upload plus pasted or PDF/TXT job-description upload
- Transparent ATS score and JD match percentage
- Skill-gap and missing-keyword analysis
- AI summary, improvement recommendations, and interview questions
- Multiple-resume comparison
- Grounded resume chat using LangChain + FAISS
- AI cover-letter generator
- Downloadable PDF analysis report
- Gemini or OpenAI provider switcher

## Quick start

1. Create a virtual environment and install dependencies.

   ~~~powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ~~~

2. Copy .env.example to .env and add at least one provider key, or enter a key directly in the app sidebar.

3. Start the app.

   ~~~powershell
   streamlit run app.py
   ~~~

## Provider configuration

The sidebar lets you choose the model and provider. The current defaults are:

- OpenAI: gpt-5.6-luna for cost-conscious resume analysis
- Gemini: gemini-3.1-flash-lite

You can replace either model ID with one available to your account. The app does not persist keys; environment variables are used only as a convenient local default.
For Gemini Resume Chat, GEMINI_EMBEDDING_MODEL defaults to models/gemini-embedding-001
for broad LangChain compatibility and can be overridden in .env.

## Privacy notes

- Resume contents remain in the Streamlit session unless you send them to the selected LLM provider.
- The FAISS index is held in memory and is not written to disk.
- Avoid using production candidate data with a provider or account that is not approved by your organization.

## Project structure

~~~text
app.py                  Streamlit interface
src/
  analysis.py           ATS scoring, AI analysis, comparisons, and RAG
  models.py             Analysis data model
  providers.py          Gemini/OpenAI LangChain adapters
  reporting.py          PDF report generator
  text_utils.py         PDF extraction and keyword heuristics
~~~
