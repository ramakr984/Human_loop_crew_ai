# Human-in-the-Loop Agent

An AI agent that treats human approval as a first-class step, not an afterthought: it proposes a plan before doing anything, waits for explicit approve/reject/feedback, and only executes once approved. Implemented two ways — a fast single-LLM Streamlit version, and a multi-agent CrewAI version with real HITL tooling.

## What It Does

Both versions follow the same principle — **propose, then wait for a human, then act** — but at different levels of sophistication:

### `app.py` — Fast Streamlit Version
- Direct Gemini calls, no agent framework overhead.
- Explicit state machine: `input → thinking → approval → executing → done`.
- At the approval stage, the user can **Approve & Execute**, **Reject**, or type feedback to **Revise Plan** (which re-runs the proposal step with the feedback folded into the query).
- Built for low latency — a couple of direct LLM calls, no multi-agent coordination.

### `loop_agent.py` — CrewAI Multi-Agent Version
- Two agents in a sequential CrewAI pipeline: a **Research Analyst** (proposes a plan) and a **Task Executor** (carries it out).
- Human oversight is enforced two ways at once: CrewAI's built-in `human_input=True` task flag (pauses each task for human feedback before it's marked complete), *and* custom tools (`human_approval`, `ask_human`) the agents can invoke mid-reasoning whenever they decide they need a decision or clarification — so approval isn't just a single gate at the end, the agents can ask for it whenever their own reasoning calls for it.
- Runs as a terminal CLI; approval happens via `input()` prompts printed with clear "🔔 HUMAN APPROVAL REQUIRED" banners.
- Falls back from Gemini to OpenAI automatically if only `OPENAI_API_KEY` is set.

## End-to-End Flow

### Streamlit (`app.py`)
```
 User submits a question
        │
        ▼
 analyze_and_propose() -> Gemini drafts a 3-5 bullet action plan
        │
        ▼
 Plan shown, stage = approval
        │
        ├── Approve -> execute_plan() runs the plan for real, result shown
        ├── Reject  -> conversation resets, nothing executes
        └── Feedback -> query is appended with the feedback, loops back
                          to analyze_and_propose() for a revised plan
```

### CrewAI (`loop_agent.py`)
```
 User query
        │
        ▼
 Research Analyst agent
   - researches and drafts a plan
   - may call human_approval / ask_human tools mid-reasoning
   - task itself pauses for human_input=True feedback before completing
        │
        ▼
 Task Executor agent (receives the research task's output as context)
   - breaks the approved plan into steps
   - calls human_approval before any significant action
   - task again pauses for human_input=True before completing
        │
        ▼
 Final result printed to the terminal
```

## Tech Stack

| Layer | Technology |
|---|---|
| Fast version | Streamlit, `google-generativeai` (direct Gemini calls) |
| Multi-agent version | CrewAI (`Agent`, `Task`, `Crew`, custom `BaseTool`s), Gemini or OpenAI as the underlying LLM |
| Config | `python-dotenv` |

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:
```env
GOOGLE_API_KEY=your_google_api_key_here
# Optional fallback for loop_agent.py if no Google key is set:
OPENAI_API_KEY=your_openai_api_key_here
```

## Running

### Streamlit version
```bash
streamlit run app.py
```
Open the URL Streamlit prints (typically `http://localhost:8501`).

### CrewAI version
```bash
python loop_agent.py
```
Runs in the terminal — answer the approval/feedback prompts as they appear.

## Project Layout

```
app.py               Streamlit HITL agent — direct Gemini calls, explicit state machine
loop_agent.py         CrewAI HITL agent — two-agent crew with custom human-approval tools
requirements.txt      Dependencies
```
