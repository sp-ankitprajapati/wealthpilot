"""Web API and demo page for the case workflow.

Runs the same LangGraph case graph as the library: ratio tools, policy retrieval, a
recommendation, then a pause for a human decision. By default the recommendation comes from
a deterministic baseline (below), so the public demo needs no model key and costs nothing to
run. It is labelled as such in every response. Set WEALTHPILOT_PROVIDER and the matching key
to use a live LLM instead (see README).

Case state lives in an in-memory checkpointer, so a paused case survives only while the
same server process is warm. That is enough for a demo; production would use a durable
checkpointer (for example SQLite or Postgres) keyed by case id.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

from .case_graph import build_case_graph, is_awaiting_approval, run_case
from .offline_demo import retrieve_policy
from .ratios import compute_ratios
from .schemas import FinancialStatement
from .synthetic_data import generate_synthetic_case
from .tools import detect_red_flags

MAX_OPEN_CASES = 200
_PAGE = Path(__file__).with_name("static").joinpath("index.html")

Profile = Literal["healthy", "illiquid", "overleveraged", "declining"]
Verdict = Literal["approve", "review", "decline"]


def baseline_verdict(red_flags: list[str]) -> Verdict:
    """Deterministic stand-in for the model's judgment, used when no LLM is configured.

    Decline when operating income cannot cover debt service or the Altman score is in the
    distress zone; review when any other flag is raised; approve when there are none. These
    mirror the bundled synthetic policy, not a validated credit model.
    """
    text = " ".join(red_flags).lower()
    if "dscr" in text and "below 1.0" in text or "distress zone" in text:
        return "decline"
    if red_flags:
        return "review"
    return "approve"


class BaselineModel:
    """Asks for policy clauses, then answers with a fixed, rule-derived verdict."""

    def __init__(self, verdict: Verdict):
        self.verdict = verdict

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        text = messages[-1].content
        if "retrieve_policy tool" in text:
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "retrieve_policy", "args": {"query": text, "k": 3}, "id": "policy"}
                ],
            )
        return AIMessage(
            content=(
                f"{self.verdict.capitalize()}: deterministic baseline from the flagged ratios and "
                "the cited policy clauses. A qualified reviewer must make the decision."
            )
        )


def _live_model():
    """Return a configured live chat model, or None when no provider is set."""
    provider = os.getenv("WEALTHPILOT_PROVIDER")
    if not provider:
        return None
    model_name = os.getenv("WEALTHPILOT_MODEL")
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model_name or "gemini-2.5-flash", temperature=0)
    if provider == "claude":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model_name or "claude-haiku-4-5", temperature=0)
    if provider == "grok":
        from langchain_xai import ChatXAI

        return ChatXAI(model=model_name or "grok-3-mini", temperature=0)
    raise RuntimeError(f"Unknown WEALTHPILOT_PROVIDER: {provider}")


class CaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Optional[Profile] = Field(
        default=None, description="Generate a synthetic statement with this risk profile."
    )
    statement: Optional[FinancialStatement] = Field(
        default=None, description="Or supply a statement yourself."
    )


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: bool
    notes: str = Field(default="", max_length=1000)
    override_verdict: Optional[Verdict] = None


class _Cases:
    """Open cases, oldest dropped first once MAX_OPEN_CASES is reached."""

    def __init__(self):
        self.checkpointer = InMemorySaver()
        self.graphs: OrderedDict[str, object] = OrderedDict()

    def add(self, case_id: str, graph) -> None:
        self.graphs[case_id] = graph
        while len(self.graphs) > MAX_OPEN_CASES:
            self.graphs.popitem(last=False)

    def get(self, case_id: str):
        graph = self.graphs.get(case_id)
        if graph is None:
            raise HTTPException(
                404, "Case not found. Demo cases are kept in memory only; start a new case."
            )
        return graph


cases = _Cases()
app = FastAPI(
    title="WealthPilot",
    description="SME underwriting workflow with cited policy retrieval and a human approval gate.",
    version="0.3.0",
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return _PAGE.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": _mode()}


def _mode() -> str:
    return "live_llm" if os.getenv("WEALTHPILOT_PROVIDER") else "deterministic_baseline"


@app.post("/api/cases")
def create_case(request: CaseRequest) -> dict:
    if (request.profile is None) == (request.statement is None):
        raise HTTPException(422, "Give exactly one of 'profile' or 'statement'.")
    statement = request.statement or generate_synthetic_case(request.profile, 1)
    case_id = uuid.uuid4().hex[:12]
    if statement.company_id.startswith("SME-"):
        statement = statement.model_copy(update={"company_id": f"{statement.company_id}-{case_id[:4]}"})

    model = _live_model()
    if model is None:
        flags = json.loads(detect_red_flags.invoke({"ratios_json": json.dumps(compute_ratios(statement))}))
        model = BaselineModel(baseline_verdict(flags))

    graph = build_case_graph(model, retrieve_policy, cases.checkpointer)
    config = {"configurable": {"thread_id": case_id}}
    state = run_case(graph, config, case_id=case_id, raw_statement_json=statement.model_dump_json())
    cases.add(case_id, graph)
    return {
        "case_id": case_id,
        "mode": _mode(),
        "measures_live_llm_quality": False,
        "statement": statement.model_dump(),
        "ratios": state.get("ratios"),
        "red_flags": state.get("red_flags"),
        "policy_findings": state.get("policy_findings"),
        "recommended_verdict": state.get("recommended_verdict"),
        "rationale": state.get("rationale"),
        "recommendation_error": state.get("recommendation_error"),
        "awaiting_human_decision": is_awaiting_approval(state),
        "final_status": state.get("final_status"),
    }


@app.post("/api/cases/{case_id}/decision")
def decide(case_id: str, decision: DecisionRequest) -> dict:
    graph = cases.get(case_id)
    config = {"configurable": {"thread_id": case_id}}
    if not graph.get_state(config).next:
        raise HTTPException(409, "This case already has a final decision.")
    if decision.override_verdict is not None and not decision.approved:
        raise HTTPException(422, "An override needs approved=true.")
    final = graph.invoke(Command(resume=decision.model_dump(exclude_none=True)), config=config)
    return {
        "case_id": case_id,
        "final_status": final.get("final_status"),
        "reviewer_notes": final.get("reviewer_notes"),
    }
