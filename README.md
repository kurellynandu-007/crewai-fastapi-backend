# CrewAI Projects — FastAPI Backend

FastAPI backend serving all **10 CrewAI projects** converted from `Agentic_AI_project.ipynb`.

- **Browser UI (`GET`)**:
  - `/` — Project dashboard with clickable cards for all 10 projects
  - `/agent1` to `/agent10` — Opens the dedicated interactive page for Project 1 to Project 10
- **API Endpoints (`POST`)**:
  - `/agent1` to `/agent10` — Accepts `{"input": "..."}` JSON and returns `{"output": "..."}` JSON
- **Health & Docs**:
  - `/health` — Server status and model info (never exposes API keys)
  - `/docs` — Interactive Swagger UI

## Projects & Routes

| Route | Project | Type | Pattern | Output |
| :--- | :--- | :--- | :--- | :--- |
| `/agent1` | Blog Post Crew | Crew | Sequential | `blog_post.md` |
| `/agent2` | Competitor Analysis Crew | Crew | Hierarchical | `report.md` |
| `/agent3` | Meeting Notes Crew | Crew | Parallel tasks | `notes.md` |
| `/agent4` | Data Report Crew | Crew | Structured output | `report.md` |
| `/agent5` | Customer Support Flow | Flow | Router | `resolution.md` |
| `/agent6` | Resume Screening Flow | Flow | Router | `results.csv` |
| `/agent7` | Bug Triage Flow | Flow + Crews | Router | `triage.md` |
| `/agent8` | Content Repurposing Flow | Flow + Crews | Parallel tasks | `content_pack.md` |
| `/agent9` | Lead Qualification Flow | Flow + Crews | Router | `leads.csv` |
| `/agent10` | Approval Report Flow | Flow + Crews | Human feedback | `final.md` |

## Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set your Gemini API key environment variable (do not hardcode it):
   ```powershell
   # Windows PowerShell
   $env:PROJECT="your_gemini_api_key"
   # Optional: override model (defaults to gemini-3.1-flash-lite)
   $env:MODEL_NAME="gemini-3.1-flash-lite"
   ```
   (`GEMINI_API_KEY` or `GOOGLE_API_KEY` are also supported.)

3. Start the server:
   ```bash
   uvicorn app:app --reload
   ```

4. Open in your browser:
   - Dashboard: `http://127.0.0.1:8000/`
   - Project 1: `http://127.0.0.1:8000/agent1`
   - Project 2: `http://127.0.0.1:8000/agent2`
   - ...
   - Project 10: `http://127.0.0.1:8000/agent10`

## Test in Postman

- **Method:** `POST`
- **URL:** `http://127.0.0.1:8000/agent1` (replace `1` with `1`–`10`)
- **Body → raw → JSON:**
  ```json
  {
    "input": "Write a blog post about how AI helps farmers."
  }
  ```
- **Response (`200 OK`):**
  ```json
  {
    "output": "..."
  }
  ```

## Repository Structure

This repository contains **only** the required three files:
- `app.py`
- `requirements.txt`
- `README.md`
