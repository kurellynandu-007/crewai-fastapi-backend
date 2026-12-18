"""CrewAI Projects FastAPI Backend.

Provides:
- POST /agent1 ... POST /agent10: JSON API accepting {"input": "..."} and returning {"output": "..."}
- GET  /                        : Dashboard listing all 10 projects with clickable links
- GET  /agent1 ... GET /agent10 : Interactive project page for each agent that calls POST /agent{n}
- GET  /health                  : Server health and configuration status (never exposes secrets)
"""

from __future__ import annotations

import html
import os
import random
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"


class MissingConfigError(RuntimeError):
    """Raised when the Gemini API key environment variable is not configured."""


class QuotaExceededError(RuntimeError):
    """Raised when Gemini returns a rate limit or quota exhaustion error."""


def get_api_key() -> str:
    """Read the Gemini API key from environment variables without ever logging it."""
    key = (
        os.getenv("PROJECT")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()
    if not key:
        raise MissingConfigError(
            "Gemini API key is missing. Set PROJECT or GEMINI_API_KEY in your environment variables."
        )
    return key


def is_api_key_configured() -> bool:
    return bool(
        (os.getenv("PROJECT") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    )


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(term in msg for term in ("429", "rate limit", "rate_limit", "resource_exhausted", "quota"))


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        term in msg
        for term in ("429", "503", "resource_exhausted", "temporarily unavailable", "rate limit", "rate_limit")
    )


# ---------------------------------------------------------------------------
# Project Definitions (1 to 10 — matching Agentic_AI_project.ipynb)
# ---------------------------------------------------------------------------

PROJECTS: list[dict[str, Any]] = [
    {
        "id": 1,
        "name": "Blog Post Crew",
        "kind": "Crew",
        "pattern": "Sequential",
        "problem": "Writing a well-researched blog post takes hours of searching, drafting and editing.",
        "steps": ["Topic", "Researcher", "Writer", "Editor", "Output"],
        "agents": ["Researcher", "Writer", "Editor"],
        "output": "blog_post.md",
        "placeholder": "Example: Write a blog post about how AI helps farmers improve crop yields and reduce water waste.",
    },
    {
        "id": 2,
        "name": "Competitor Analysis Crew",
        "kind": "Crew",
        "pattern": "Hierarchical",
        "problem": "Tracking competitor products, prices and messaging takes hours of manual research.",
        "steps": ["Competitor URLs", "Manager", "Scraper", "Pricing Analyst", "Strategist", "Output"],
        "agents": ["Site Analyst", "Pricing Analyst", "Strategist"],
        "output": "report.md",
        "placeholder": "Example: Compare two SaaS project management tools — Notion and Linear — on pricing, positioning, and target audience.",
    },
    {
        "id": 3,
        "name": "Meeting Notes Crew",
        "kind": "Crew",
        "pattern": "Parallel tasks",
        "problem": "Meeting summaries, decisions and action items take time to prepare.",
        "steps": ["Transcript", "Summarizer", "Action Finder", "Decision Logger", "Formatter"],
        "agents": ["Summarizer", "Action Finder", "Decision Logger"],
        "output": "notes.md",
        "placeholder": "Example: Paste a meeting transcript discussing Q3 launch dates, owners, blockers, and decisions.",
    },
    {
        "id": 4,
        "name": "Data Report Crew",
        "kind": "Crew",
        "pattern": "Structured output",
        "problem": "Turning sales CSV files into readable reports is repetitive work.",
        "steps": ["CSV", "Data Analyst", "Insight Writer", "Reviewer", "Report"],
        "agents": ["Data Analyst", "Insight Writer", "Reviewer"],
        "output": "report.md",
        "placeholder": "Example:\nMonth,Product,Units,Revenue\nJan,Widget A,120,2400\nFeb,Widget A,150,3000\nMar,Widget B,90,2700",
    },
    {
        "id": 5,
        "name": "Customer Support Flow",
        "kind": "Flow",
        "pattern": "Router",
        "problem": "Support tickets need to be categorized and sent to the right handler.",
        "steps": ["Receive ticket", "Categorize", "Router", "Handle ticket", "Resolve"],
        "agents": ["Ticket Categorizer", "Router", "Support Specialist"],
        "output": "resolution.md",
        "placeholder": "Example: I was charged twice for my monthly subscription and would like a refund on the duplicate payment.",
    },
    {
        "id": 6,
        "name": "Resume Screening Flow",
        "kind": "Flow",
        "pattern": "Router",
        "problem": "Reviewing large numbers of resumes takes recruiters days.",
        "steps": ["Load resumes", "Score resume", "Router", "Summarize or reject", "Results"],
        "agents": ["Resume Scorer", "Router", "Summary Reviewer"],
        "output": "results.csv",
        "placeholder": "Example: Job: Python Backend Developer (FastAPI, SQL, Docker). Candidate: 3 years Python, built REST APIs with FastAPI and PostgreSQL.",
    },
    {
        "id": 7,
        "name": "Bug Triage Flow",
        "kind": "Flow + Crews",
        "pattern": "Router",
        "problem": "Uncategorized issues can cause urgent bugs to go unnoticed.",
        "steps": ["Read issue", "Classify issue", "Router", "Specialist crew", "Reply"],
        "agents": ["Issue Classifier", "Router", "Specialist Crew"],
        "output": "triage.md",
        "placeholder": "Example: Critical crash on checkout page when users apply a discount code on mobile Safari.",
    },
    {
        "id": 8,
        "name": "Content Repurposing Flow",
        "kind": "Flow + Crews",
        "pattern": "Parallel tasks",
        "problem": "Rewriting one article for multiple platforms wastes time.",
        "steps": ["Load article", "Extract points", "LinkedIn + Thread + Newsletter", "Combine outputs"],
        "agents": ["LinkedIn Writer", "Thread Writer", "Newsletter Writer"],
        "output": "content_pack.md",
        "placeholder": "Example: Paste a short article or key points about why automated testing saves engineering teams time.",
    },
    {
        "id": 9,
        "name": "Lead Qualification Flow",
        "kind": "Flow + Crews",
        "pattern": "Router",
        "problem": "Sales teams spend too much time on cold leads while hot leads wait.",
        "steps": ["Capture lead", "Enrich lead", "Score lead", "Router", "Log lead"],
        "agents": ["Lead Enricher", "Lead Scorer", "Outreach Specialist"],
        "output": "leads.csv",
        "placeholder": "Example: Acme Corp, 200 employees. Budget approved and urgently looking for a demo this week; ready to buy.",
    },
    {
        "id": 10,
        "name": "Approval Report Flow",
        "kind": "Flow + Crews",
        "pattern": "Human feedback",
        "problem": "Publishing unchecked AI-generated reports risks errors.",
        "steps": ["Topic", "Research", "Draft", "Human review", "Approve or revise"],
        "agents": ["Researcher", "Report Drafter", "Human Review Gate"],
        "output": "final.md",
        "placeholder": "Example: Quarterly summary of renewable energy adoption trends for executive review.",
    },
]

PROJECT_BY_ID: dict[int, dict[str, Any]] = {p["id"]: p for p in PROJECTS}


# ---------------------------------------------------------------------------
# Request / Response Models (strictly matching assignment spec)
# ---------------------------------------------------------------------------

class Query(BaseModel):
    input: str = Field(..., description="Text input for the selected agent project.")


class QueryResponse(BaseModel):
    output: str = Field(..., description="Generated output text from the agent project.")


# ---------------------------------------------------------------------------
# Gemini & CrewAI Execution Helpers (lazy imports so UI loads cleanly first)
# ---------------------------------------------------------------------------

def gemini_text(prompt: str, retries: int = 3) -> str:
    """Call Gemini with limited retries for transient quota errors."""
    api_key = get_api_key()
    from google import genai

    client = genai.Client(api_key=api_key)

    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )
            text = getattr(response, "text", None)
            if not text:
                raise ValueError("Gemini returned an empty response.")
            return text
        except Exception as exc:
            if _is_quota_error(exc) and attempt == retries - 1:
                raise QuotaExceededError(
                    "Gemini request quota or rate limit was reached. Please wait and try again."
                ) from exc
            if not _is_transient_error(exc) or attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt + random.random(), 8))

    raise RuntimeError("Gemini request failed.")


def build_crew(project: dict[str, Any]):
    """Build a sequential CrewAI Crew for crew-based projects (1-4)."""
    api_key = get_api_key()
    os.environ["GEMINI_API_KEY"] = api_key

    from crewai import Agent, Crew, LLM, Process, Task

    llm = LLM(
        model=f"gemini/{MODEL_NAME}",
        api_key=api_key,
        temperature=0.3,
        max_tokens=1200,
        timeout=90,
    )

    roles = project.get("agents") or project["steps"]
    role_1 = roles[0]
    role_2 = roles[1] if len(roles) > 1 else "Content Specialist"
    role_3 = roles[2] if len(roles) > 2 else "Quality Reviewer"

    researcher = Agent(
        role=role_1,
        goal=f"Analyze the user's input for {project['name']}.",
        backstory="You are a careful specialist who extracts relevant facts and structure.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    writer = Agent(
        role=role_2,
        goal="Produce a useful, accurate first version of the result.",
        backstory="You turn analysis into clear, actionable content without inventing facts.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    reviewer = Agent(
        role=role_3,
        goal="Check the result for completeness, clarity, and errors.",
        backstory="You are a detail-oriented reviewer who polishes the final deliverable.",
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task1 = Task(
        description=(
            f"Project: {project['name']}\n"
            f"Pattern: {project['pattern']}\n"
            f"Problem: {project['problem']}\n"
            "Analyze this input and identify the key information:\n"
            "{user_input}"
        ),
        expected_output="A concise, accurate analysis of the supplied input.",
        agent=researcher,
    )

    task2 = Task(
        description=(
            "Use the preceding analysis to produce the requested result. "
            "Be specific, structured, and useful. Do not invent facts."
        ),
        expected_output="A complete first draft tailored to the project goal.",
        agent=writer,
        context=[task1],
    )

    task3 = Task(
        description=(
            "Review the draft, correct inconsistencies, and produce the "
            "final answer. Clearly flag any missing information."
        ),
        expected_output="A polished final result ready for delivery.",
        agent=reviewer,
        context=[task2],
    )

    return Crew(
        agents=[researcher, writer, reviewer],
        tasks=[task1, task2, task3],
        process=Process.sequential,
        verbose=False,
    )


def route_project(project_name: str, user_input: str) -> str:
    """Return a readable route label for the selected project."""
    text = (user_input or "").lower()

    if project_name == "Customer Support Flow":
        if any(word in text for word in ("billing", "payment", "refund", "invoice", "charged", "subscription")):
            return "Billing Support"
        if any(word in text for word in ("login", "password", "account", "access")):
            return "Account Access Support"
        return "Technical Support"

    if project_name == "Bug Triage Flow":
        if any(word in text for word in ("crash", "critical", "security", "blocked", "error", "broken", "fail")):
            return "Bug Specialist"
        if any(word in text for word in ("feature", "enhancement", "request", "add ")):
            return "Feature Specialist"
        return "Documentation Specialist"

    if project_name == "Lead Qualification Flow":
        if any(word in text for word in ("budget", "ready to buy", "urgent", "demo")):
            return "Hot Lead"
        if any(word in text for word in ("interested", "exploring", "soon", "considering")):
            return "Warm Lead"
        return "Cold Lead"

    if project_name == "Resume Screening Flow":
        return "Resume Evaluation"
    if project_name == "Content Repurposing Flow":
        return "LinkedIn + Social Thread + Newsletter"
    if project_name == "Approval Report Flow":
        return "Human Review Required"
    if project_name == "Blog Post Crew":
        return "Research -> Writing -> Editing"
    if project_name == "Competitor Analysis Crew":
        return "Competitor Research -> Analysis"
    if project_name == "Meeting Notes Crew":
        return "Summary + Action Items + Decisions"
    if project_name == "Data Report Crew":
        return "Data Analysis -> Insights -> Review"

    return "Standard Processing"


def run_flow(project_name: str, user_input: str) -> str:
    """Execute one of the 6 CrewAI Flow projects (5-10)."""
    from crewai.flow.flow import Flow, and_, listen, or_, router, start

    class ProjectState(BaseModel):
        user_input: str = ""
        route: str = ""
        result: str = ""
        approved: bool = False
        linkedin: str = ""
        twitter: str = ""
        newsletter: str = ""

    class CustomerSupportFlow(Flow[ProjectState]):
        @start()
        def receive_ticket(self):
            return self.state.user_input

        @listen(receive_ticket)
        def categorize_ticket(self, ticket):
            text = ticket.lower()
            if any(x in text for x in ("refund", "billing", "payment", "invoice", "charged", "subscription")):
                self.state.route = "billing"
            elif any(x in text for x in ("password", "login", "account", "access")):
                self.state.route = "account_access"
            else:
                self.state.route = "technical_support"
            return self.state.route

        @router(categorize_ticket)
        def route_ticket(self, category):
            return category

        @listen("billing")
        def handle_billing(self):
            return "Billing Support"

        @listen("account_access")
        def handle_access(self):
            return "Account Access Support"

        @listen("technical_support")
        def handle_technical(self):
            return "Technical Support"

        @listen(or_(handle_billing, handle_access, handle_technical))
        def resolve_ticket(self, handler):
            self.state.result = gemini_text(
                f"Act as a customer support assistant. "
                f"Category: {self.state.route}. "
                f"Assigned team: {handler}. "
                f"Ticket: {self.state.user_input}. "
                "Draft a helpful response. Do not claim an actual refund "
                "or account change has occurred."
            )
            return self.state.result

    class ResumeScreeningFlow(Flow[ProjectState]):
        @start()
        def load_resume(self):
            return self.state.user_input

        @listen(load_resume)
        def assess_resume(self, resume):
            self.state.result = gemini_text(
                "Assist a recruiter with a preliminary, job-related resume review.\n"
                f"Job criteria and resume text:\n{resume}\n"
                "Summarize only job-related skills and evidence, identify "
                "missing information, and list questions for a human recruiter. "
                "Do not infer protected characteristics or make a final "
                "employment decision."
            )
            return self.state.result

    class BugTriageFlow(Flow[ProjectState]):
        @start()
        def read_issue(self):
            return self.state.user_input

        @listen(read_issue)
        def classify_issue(self, issue):
            text = issue.lower()
            if any(x in text for x in ("crash", "critical", "security", "blocked", "error", "broken", "fail")):
                self.state.route = "bug"
            elif any(x in text for x in ("feature", "enhancement", "add ")):
                self.state.route = "feature"
            else:
                self.state.route = "question"
            return self.state.route

        @router(classify_issue)
        def route_type(self, label):
            return label

        @listen("bug")
        def bug_crew(self):
            return "Bug Specialist"

        @listen("feature")
        def feature_crew(self):
            return "Feature Specialist"

        @listen("question")
        def answer_crew(self):
            return "Documentation Specialist"

        @listen(or_(bug_crew, feature_crew, answer_crew))
        def produce_triage(self, specialist):
            self.state.result = gemini_text(
                "Classify and triage this software issue.\n"
                f"Type: {self.state.route}\n"
                f"Assigned specialist: {specialist}\n"
                f"Issue: {self.state.user_input}\n"
                "Give severity, reasoning, and recommended next steps. "
                "Do not claim that a ticket was actually created."
            )
            return self.state.result

    class ContentRepurposingFlow(Flow[ProjectState]):
        @start()
        def create_linkedin_post(self):
            self.state.linkedin = gemini_text(
                f"Write a professional LinkedIn post based on:\n{self.state.user_input}"
            )
            return self.state.linkedin

        @start()
        def create_tweet_thread(self):
            self.state.twitter = gemini_text(
                f"Write a 6-post social thread based on:\n{self.state.user_input}"
            )
            return self.state.twitter

        @start()
        def create_newsletter(self):
            self.state.newsletter = gemini_text(
                "Write a newsletter introduction and 3 bullet points based on:\n"
                f"{self.state.user_input}"
            )
            return self.state.newsletter

        @listen(and_(create_linkedin_post, create_tweet_thread, create_newsletter))
        def assemble_content_pack(self):
            self.state.result = (
                "# LinkedIn Post\n\n" + self.state.linkedin
                + "\n\n# Social Thread\n\n" + self.state.twitter
                + "\n\n# Newsletter\n\n" + self.state.newsletter
            )
            return self.state.result

    class LeadQualificationFlow(Flow[ProjectState]):
        @start()
        def capture_lead(self):
            return self.state.user_input

        @listen(capture_lead)
        def score_lead(self, lead):
            text = lead.lower()
            if any(x in text for x in ("budget", "ready to buy", "urgent", "demo")):
                self.state.route = "hot"
            elif any(x in text for x in ("interested", "exploring", "soon", "considering")):
                self.state.route = "warm"
            else:
                self.state.route = "cold"
            return self.state.route

        @router(score_lead)
        def route_lead(self, category):
            return category

        @listen("hot")
        def outreach(self):
            return "Draft a personalized outreach email"

        @listen("warm")
        def nurture(self):
            return "Prepare a nurture plan"

        @listen("cold")
        def archive(self):
            return "Record for later review"

        @listen(or_(outreach, nurture, archive))
        def prepare_lead_result(self, action):
            self.state.result = gemini_text(
                f"Lead category: {self.state.route}\n"
                f"Suggested action: {action}\n"
                f"Lead information: {self.state.user_input}\n"
                "Provide a qualification summary and recommended next step. "
                "Do not invent contact details or send messages."
            )
            return self.state.result

    class ApprovalReportFlow(Flow[ProjectState]):
        @start()
        def collect_topic(self):
            return self.state.user_input

        @listen(collect_topic)
        def draft_report(self, topic):
            self.state.result = gemini_text(
                f"Draft a report on: {topic}\n"
                "Separate verified information from assumptions and clearly mark uncertain "
                "claims for verification. Label the result DRAFT — AWAITING HUMAN APPROVAL."
            )
            return self.state.result

    flow_map = {
        "Customer Support Flow": CustomerSupportFlow,
        "Resume Screening Flow": ResumeScreeningFlow,
        "Bug Triage Flow": BugTriageFlow,
        "Content Repurposing Flow": ContentRepurposingFlow,
        "Lead Qualification Flow": LeadQualificationFlow,
        "Approval Report Flow": ApprovalReportFlow,
    }

    flow = flow_map[project_name]()
    result = flow.kickoff(inputs={"user_input": user_input})
    return str(result)


FLOW_NAMES = {
    "Customer Support Flow",
    "Resume Screening Flow",
    "Bug Triage Flow",
    "Content Repurposing Flow",
    "Lead Qualification Flow",
    "Approval Report Flow",
}


def execute_project(project_id: int, user_input: str) -> QueryResponse:
    """Run the selected CrewAI Crew or Flow and return QueryResponse({'output': ...})."""
    cleaned = (user_input or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    project = PROJECT_BY_ID[project_id]
    project_name = project["name"]

    # Check API key before doing any heavy import or execution.
    try:
        get_api_key()
    except MissingConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    try:
        if project_name in FLOW_NAMES:
            output = run_flow(project_name, cleaned)
        else:
            crew = build_crew(project)
            result = crew.kickoff(inputs={"user_input": cleaned})
            output = str(result)
        return QueryResponse(output=output)
    except QuotaExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Required dependency is not installed ({exc.name}). "
                "Install dependencies with: pip install -r requirements.txt"
            ),
        ) from exc
    except Exception as exc:
        if _is_quota_error(exc):
            raise HTTPException(
                status_code=429,
                detail="Gemini request quota or rate limit was reached. Please wait and try again.",
            ) from exc
        raise HTTPException(
            status_code=500,
            detail=f"{project_name} failed ({type(exc).__name__}): {str(exc)[:300]}",
        ) from exc


# ---------------------------------------------------------------------------
# HTML UI Templates (served on GET / and GET /agent1 ... GET /agent10)
# ---------------------------------------------------------------------------

BASE_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #64748b;
  --accent: #fa594e;
  --accent-dark: #e04439;
  --ok: #059669;
  --warn: #d97706;
  --code-bg: #f1f5f9;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  background: radial-gradient(circle at top center, #fff1f0 0%, var(--bg) 42%) fixed;
  color: var(--text);
  line-height: 1.55;
  min-height: 100vh;
}
.container {
  max-width: 1120px;
  margin: 0 auto;
  padding: 28px 18px 64px;
}
.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 28px;
}
.brand {
  text-decoration: none;
  color: var(--text);
  font-weight: 800;
  font-size: 18px;
  letter-spacing: -0.02em;
}
.brand span { color: var(--accent); }
.nav-right {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 12px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  text-decoration: none;
}
.pill:hover { border-color: #cbd5e1; color: var(--text); }
.pill.ok { color: var(--ok); border-color: #a7f3d0; background: #ecfdf5; }
.pill.warn { color: var(--warn); border-color: #fde68a; background: #fffbeb; }
.hero {
  text-align: center;
  padding: 28px 8px 34px;
}
.hero h1 {
  font-size: clamp(34px, 6vw, 58px);
  line-height: 1.08;
  font-weight: 800;
  letter-spacing: -0.03em;
  margin-bottom: 14px;
}
.accent { color: var(--accent); }
.subtitle {
  color: var(--muted);
  font-size: 17px;
  max-width: 680px;
  margin: 0 auto;
}
.grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin-top: 24px;
}
.card {
  display: flex;
  gap: 16px;
  padding: 20px;
  border: 1px solid var(--border);
  border-radius: 16px;
  background: var(--surface);
  text-decoration: none;
  color: inherit;
  transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
}
.card:hover {
  transform: translateY(-2px);
  border-color: #fca5a5;
  box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
}
.num {
  color: var(--accent);
  font-size: 24px;
  font-weight: 800;
  line-height: 1.1;
  min-width: 34px;
}
.card-body { flex: 1; min-width: 0; }
.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.card h3 { font-size: 17px; font-weight: 700; }
.route-badge {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  font-weight: 600;
  color: var(--accent-dark);
  background: #fff1f0;
  border: 1px solid #fecaca;
  padding: 2px 8px;
  border-radius: 8px;
  white-space: nowrap;
}
.tags {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 10px;
}
.tag {
  font-size: 11px;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--border);
  color: #475569;
  background: #f8fafc;
}
.tag.primary {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
.card p { font-size: 14px; color: var(--muted); }
.card-foot {
  margin-top: 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 13px;
  font-weight: 600;
  color: var(--accent);
}
.info-panel {
  margin-top: 28px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px 22px;
}
.info-panel h2 { font-size: 16px; margin-bottom: 8px; }
pre, code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background: var(--code-bg);
  border-radius: 8px;
}
code { padding: 2px 6px; font-size: 13px; }
pre {
  padding: 14px 16px;
  overflow-x: auto;
  font-size: 13px;
  border: 1px solid var(--border);
  margin-top: 8px;
}
/* Project Detail Page */
.switcher {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 18px;
}
.sw-link {
  text-decoration: none;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  font-weight: 600;
  padding: 5px 10px;
  border-radius: 9px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: #475569;
}
.sw-link:hover { border-color: #fca5a5; color: var(--accent-dark); }
.sw-link.active {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 26px;
  box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
}
.project-title-row {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.big-num {
  font-size: 32px;
  font-weight: 800;
  color: var(--accent);
  line-height: 1;
}
.panel h1 {
  font-size: clamp(24px, 4vw, 34px);
  letter-spacing: -0.02em;
}
.problem {
  color: var(--muted);
  font-size: 15px;
  margin: 12px 0 18px;
}
.workflow {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin: 12px 0 22px;
  padding: 14px;
  background: #f8fafc;
  border: 1px solid var(--border);
  border-radius: 12px;
}
.step {
  padding: 5px 11px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
}
.arrow { color: var(--accent); font-weight: 800; }
label {
  display: block;
  font-size: 14px;
  font-weight: 700;
  margin-bottom: 8px;
}
textarea {
  width: 100%;
  min-height: 140px;
  padding: 14px;
  border: 1px solid #cbd5e1;
  border-radius: 12px;
  font: inherit;
  font-size: 14px;
  resize: vertical;
  color: var(--text);
  background: #ffffff;
}
textarea:focus {
  outline: none;
  border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(250, 89, 78, 0.16);
}
.actions {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-top: 14px;
}
button.primary {
  background: var(--accent);
  color: #ffffff;
  border: none;
  border-radius: 10px;
  padding: 11px 22px;
  font-size: 14px;
  font-weight: 700;
  cursor: pointer;
}
button.primary:hover { background: var(--accent-dark); }
button.primary:disabled { opacity: 0.6; cursor: not-allowed; }
button.secondary {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 9px 14px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
button.secondary:hover { background: #f8fafc; }
.status-msg {
  font-size: 13px;
  color: var(--muted);
}
.error-box {
  display: none;
  margin-top: 16px;
  padding: 14px 16px;
  border-radius: 12px;
  border: 1px solid #fecaca;
  background: #fef2f2;
  color: #991b1b;
  font-size: 14px;
}
.output-box {
  display: none;
  margin-top: 20px;
  border: 1px solid var(--border);
  border-radius: 14px;
  overflow: hidden;
}
.output-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding: 10px 14px;
  background: #f8fafc;
  border-bottom: 1px solid var(--border);
  font-size: 13px;
  font-weight: 700;
}
.output-content {
  padding: 16px;
  white-space: pre-wrap;
  word-wrap: break-word;
  font-size: 14px;
  line-height: 1.65;
  background: #ffffff;
}
.pager {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  margin-top: 20px;
}
.pager a {
  text-decoration: none;
  color: var(--text);
  font-size: 14px;
  font-weight: 600;
  padding: 9px 14px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface);
}
.pager a:hover { border-color: #fca5a5; color: var(--accent-dark); }
footer {
  margin-top: 34px;
  text-align: center;
  font-size: 13px;
  color: var(--muted);
}
@media (max-width: 720px) {
  .grid { grid-template-columns: 1fr; }
  .panel { padding: 18px; }
}
"""


def _status_pill() -> str:
    if is_api_key_configured():
        return f'<span class="pill ok">Gemini Key Ready ({html.escape(MODEL_NAME)})</span>'
    return '<span class="pill warn">API Key Missing (set PROJECT / GEMINI_API_KEY)</span>'


def render_home_page() -> str:
    cards: list[str] = []
    for p in PROJECTS:
        pid = p["id"]
        cards.append(
            f"""
            <a class="card" href="/agent{pid}">
              <div class="num">{pid:02}</div>
              <div class="card-body">
                <div class="card-head">
                  <h3>{html.escape(p["name"])}</h3>
                  <span class="route-badge">/agent{pid}</span>
                </div>
                <div class="tags">
                  <span class="tag primary">{html.escape(p["kind"])}</span>
                  <span class="tag">{html.escape(p["pattern"])}</span>
                </div>
                <p>{html.escape(p["problem"])}</p>
                <div class="card-foot">
                  <span>Open Project {pid}</span>
                  <span>→</span>
                </div>
              </div>
            </a>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>crewAI | Projects</title>
  <style>{BASE_CSS}</style>
</head>
<body>
  <div class="container">
    <nav class="topbar">
      <a class="brand" href="/"><span>crewAI</span> | Projects</a>
      <div class="nav-right">
        {_status_pill()}
        <a class="pill" href="/docs">Swagger /docs</a>
        <a class="pill" href="/health">Health JSON</a>
      </div>
    </nav>

    <header class="hero">
      <h1><span class="accent">crewAI</span> | Projects</h1>
      <p class="subtitle">
        10 projects built with AI crews and flows. Click any project card below to open
        <code>/agent1</code> through <code>/agent10</code>, or send JSON POST requests directly.
      </p>
    </header>

    <section class="grid">
      {"".join(cards)}
    </section>

    <section class="info-panel">
      <h2>FastAPI Backend Contract (Postman / Evaluation)</h2>
      <p style="font-size:14px;color:var(--muted);">
        Every route <code>POST /agent1</code> to <code>POST /agent10</code> accepts JSON text input and returns JSON output:
      </p>
      <pre>POST /agent1
Content-Type: application/json

{{
  "input": "Write a blog post about how AI helps farmers."
}}

Response 200 OK:
{{
  "output": "..."
}}</pre>
    </section>

    <footer>CrewAI Projects · Gemini-powered FastAPI Backend</footer>
  </div>
</body>
</html>"""


def render_project_page(project_id: int) -> str:
    p = PROJECT_BY_ID[project_id]
    name = html.escape(p["name"])
    kind = html.escape(p["kind"])
    pattern = html.escape(p["pattern"])
    problem = html.escape(p["problem"])
    out_file = html.escape(p["output"])
    placeholder = html.escape(p["placeholder"])

    switcher_links = []
    for item in PROJECTS:
        iid = item["id"]
        active = "active" if iid == project_id else ""
        switcher_links.append(
            f'<a class="sw-link {active}" href="/agent{iid}" title="{html.escape(item["name"])}">/agent{iid}</a>'
        )

    step_nodes = []
    for idx, step in enumerate(p["steps"]):
        if idx > 0:
            step_nodes.append('<span class="arrow">→</span>')
        step_nodes.append(f'<span class="step">{html.escape(step)}</span>')

    prev_link = (
        f'<a href="/agent{project_id - 1}">← Project {project_id - 1}: {html.escape(PROJECT_BY_ID[project_id - 1]["name"])}</a>'
        if project_id > 1
        else '<a href="/">← All Projects</a>'
    )
    next_link = (
        f'<a href="/agent{project_id + 1}">Project {project_id + 1}: {html.escape(PROJECT_BY_ID[project_id + 1]["name"])} →</a>'
        if project_id < len(PROJECTS)
        else '<a href="/">All Projects →</a>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agent {project_id}: {name} | crewAI</title>
  <style>{BASE_CSS}</style>
</head>
<body>
  <div class="container">
    <nav class="topbar">
      <a class="brand" href="/"><span>crewAI</span> | Projects</a>
      <div class="nav-right">
        {_status_pill()}
        <a class="pill" href="/">← All Projects</a>
        <a class="pill" href="/docs">Swagger /docs</a>
      </div>
    </nav>

    <div class="switcher" aria-label="Switch project">
      {"".join(switcher_links)}
    </div>

    <main class="panel">
      <div class="project-title-row">
        <span class="big-num">{project_id:02}</span>
        <h1>{name}</h1>
        <span class="route-badge">POST /agent{project_id}</span>
      </div>

      <div class="tags">
        <span class="tag primary">{kind}</span>
        <span class="tag">{pattern}</span>
        <span class="tag">Output: {out_file}</span>
      </div>

      <p class="problem">{problem}</p>

      <div class="workflow" aria-label="Workflow steps">
        {"".join(step_nodes)}
      </div>

      <form id="agentForm">
        <label for="userInput">Project input</label>
        <textarea id="userInput" name="input" placeholder="{placeholder}" required></textarea>
        <div class="actions">
          <button type="submit" class="primary" id="runBtn">Run Project {project_id}</button>
          <span class="status-msg" id="statusMsg"></span>
        </div>
      </form>

      <div class="error-box" id="errorBox" role="alert"></div>

      <section class="output-box" id="outputBox">
        <div class="output-head">
          <span id="outputLabel">Generated Output (<code>{out_file}</code>)</span>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button type="button" class="secondary" id="copyBtn">Copy</button>
            <button type="button" class="secondary" id="downloadBtn">Download</button>
            <button type="button" class="secondary" id="clearBtn">Clear</button>
          </div>
        </div>
        <div class="output-content" id="outputContent"></div>
      </section>

      <section class="info-panel" style="margin-top:24px;">
        <h2>API Request Format</h2>
        <pre>POST /agent{project_id}
Content-Type: application/json

{{
  "input": "your text here"
}}</pre>
      </section>
    </main>

    <div class="pager">
      {prev_link}
      {next_link}
    </div>

    <footer>CrewAI Projects · Route <code>/agent{project_id}</code></footer>
  </div>

  <script>
    const ENDPOINT = "/agent{project_id}";
    const STORAGE_KEY = "crewai_last_run_agent_{project_id}";
    const OUTPUT_FILENAME = {p["output"]!r};
    const form = document.getElementById("agentForm");
    const inputEl = document.getElementById("userInput");
    const runBtn = document.getElementById("runBtn");
    const statusMsg = document.getElementById("statusMsg");
    const errorBox = document.getElementById("errorBox");
    const outputBox = document.getElementById("outputBox");
    const outputLabel = document.getElementById("outputLabel");
    const outputContent = document.getElementById("outputContent");
    const copyBtn = document.getElementById("copyBtn");
    const downloadBtn = document.getElementById("downloadBtn");
    const clearBtn = document.getElementById("clearBtn");

    let latestOutput = "";

    function showSavedOutput(outputText, labelText) {{
      latestOutput = outputText || "";
      outputContent.textContent = latestOutput;
      outputLabel.textContent = labelText;
      outputBox.style.display = latestOutput ? "block" : "none";
    }}

    // Restore the last generated output for this project when reopening the page
    try {{
      const savedRaw = localStorage.getItem(STORAGE_KEY);
      if (savedRaw) {{
        const saved = JSON.parse(savedRaw);
        if (saved && saved.output) {{
          if (saved.input && !inputEl.value) {{
            inputEl.value = saved.input;
          }}
          const when = saved.timestamp ? " (" + saved.timestamp + ")" : "";
          showSavedOutput(saved.output, "Last Saved Output — " + OUTPUT_FILENAME + when);
        }}
      }}
    }} catch (_) {{}}

    form.addEventListener("submit", async (event) => {{
      event.preventDefault();
      const text = inputEl.value.trim();
      errorBox.style.display = "none";

      if (!text) {{
        errorBox.textContent = "Please enter some input before running the project.";
        errorBox.style.display = "block";
        return;
      }}

      runBtn.disabled = true;
      runBtn.textContent = "Running...";
      statusMsg.textContent = "Sending POST request to " + ENDPOINT + "...";

      try {{
        const res = await fetch(ENDPOINT, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ input: text }}),
        }});

        const data = await res.json().catch(() => ({{}}));

        if (!res.ok) {{
          throw new Error(data.detail || ("Request failed with status " + res.status));
        }}

        const timestamp = new Date().toLocaleString();
        showSavedOutput(data.output || "", "Generated Output — " + OUTPUT_FILENAME + " (" + timestamp + ")");
        try {{
          localStorage.setItem(
            STORAGE_KEY,
            JSON.stringify({{ input: text, output: data.output || "", timestamp }})
          );
        }} catch (_) {{}}
        statusMsg.textContent = "Done (saved in browser).";
      }} catch (err) {{
        errorBox.textContent = err.message || "Unexpected error while running the project.";
        errorBox.style.display = "block";
        statusMsg.textContent = "";
      }} finally {{
        runBtn.disabled = false;
        runBtn.textContent = "Run Project {project_id}";
      }}
    }});

    copyBtn.addEventListener("click", async () => {{
      if (!latestOutput) return;
      try {{
        await navigator.clipboard.writeText(latestOutput);
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
      }} catch (_) {{
        copyBtn.textContent = "Select & Copy";
      }}
    }});

    downloadBtn.addEventListener("click", () => {{
      if (!latestOutput) return;
      const blob = new Blob([latestOutput], {{ type: "text/plain;charset=utf-8" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = OUTPUT_FILENAME;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    }});

    clearBtn.addEventListener("click", () => {{
      latestOutput = "";
      outputContent.textContent = "";
      outputBox.style.display = "none";
      statusMsg.textContent = "";
      try {{
        localStorage.removeItem(STORAGE_KEY);
      }} catch (_) {{}}
    }});
  </script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# FastAPI App & Routes
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CrewAI Projects FastAPI Backend",
    description=(
        "FastAPI server exposing 10 CrewAI projects. "
        "POST /agent1 .. /agent10 accept {\"input\": \"...\"} and return {\"output\": \"...\"}. "
        "GET / and GET /agent1 .. /agent10 serve interactive HTML pages."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return HTMLResponse(render_home_page())


@app.get("/health")
def health():
    return {
        "status": "ok",
        "projects": len(PROJECTS),
        "model": MODEL_NAME,
        "api_key_configured": is_api_key_configured(),
    }


# --- Project 1: Blog Post Crew ---
@app.get("/agent1", response_class=HTMLResponse, include_in_schema=False)
def agent1_page():
    return HTMLResponse(render_project_page(1))


@app.post("/agent1", response_model=QueryResponse, summary="Project 1: Blog Post Crew")
def agent1(q: Query):
    return execute_project(1, q.input)


# --- Project 2: Competitor Analysis Crew ---
@app.get("/agent2", response_class=HTMLResponse, include_in_schema=False)
def agent2_page():
    return HTMLResponse(render_project_page(2))


@app.post("/agent2", response_model=QueryResponse, summary="Project 2: Competitor Analysis Crew")
def agent2(q: Query):
    return execute_project(2, q.input)


# --- Project 3: Meeting Notes Crew ---
@app.get("/agent3", response_class=HTMLResponse, include_in_schema=False)
def agent3_page():
    return HTMLResponse(render_project_page(3))


@app.post("/agent3", response_model=QueryResponse, summary="Project 3: Meeting Notes Crew")
def agent3(q: Query):
    return execute_project(3, q.input)


# --- Project 4: Data Report Crew ---
@app.get("/agent4", response_class=HTMLResponse, include_in_schema=False)
def agent4_page():
    return HTMLResponse(render_project_page(4))


@app.post("/agent4", response_model=QueryResponse, summary="Project 4: Data Report Crew")
def agent4(q: Query):
    return execute_project(4, q.input)


# --- Project 5: Customer Support Flow ---
@app.get("/agent5", response_class=HTMLResponse, include_in_schema=False)
def agent5_page():
    return HTMLResponse(render_project_page(5))


@app.post("/agent5", response_model=QueryResponse, summary="Project 5: Customer Support Flow")
def agent5(q: Query):
    return execute_project(5, q.input)


# --- Project 6: Resume Screening Flow ---
@app.get("/agent6", response_class=HTMLResponse, include_in_schema=False)
def agent6_page():
    return HTMLResponse(render_project_page(6))


@app.post("/agent6", response_model=QueryResponse, summary="Project 6: Resume Screening Flow")
def agent6(q: Query):
    return execute_project(6, q.input)


# --- Project 7: Bug Triage Flow ---
@app.get("/agent7", response_class=HTMLResponse, include_in_schema=False)
def agent7_page():
    return HTMLResponse(render_project_page(7))


@app.post("/agent7", response_model=QueryResponse, summary="Project 7: Bug Triage Flow")
def agent7(q: Query):
    return execute_project(7, q.input)


# --- Project 8: Content Repurposing Flow ---
@app.get("/agent8", response_class=HTMLResponse, include_in_schema=False)
def agent8_page():
    return HTMLResponse(render_project_page(8))


@app.post("/agent8", response_model=QueryResponse, summary="Project 8: Content Repurposing Flow")
def agent8(q: Query):
    return execute_project(8, q.input)


# --- Project 9: Lead Qualification Flow ---
@app.get("/agent9", response_class=HTMLResponse, include_in_schema=False)
def agent9_page():
    return HTMLResponse(render_project_page(9))


@app.post("/agent9", response_model=QueryResponse, summary="Project 9: Lead Qualification Flow")
def agent9(q: Query):
    return execute_project(9, q.input)


# --- Project 10: Approval Report Flow ---
@app.get("/agent10", response_class=HTMLResponse, include_in_schema=False)
def agent10_page():
    return HTMLResponse(render_project_page(10))


@app.post("/agent10", response_model=QueryResponse, summary="Project 10: Approval Report Flow")
def agent10(q: Query):
    return execute_project(10, q.input)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
