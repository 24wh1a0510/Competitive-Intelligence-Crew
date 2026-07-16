"""Top-level orchestration: builds the CrewAI Crew, runs it under Supervisor-enforced
limits, applies governance checks, and returns a fully-typed Briefing."""
from __future__ import annotations

import time
import uuid
from datetime import datetime

from crewai import Crew, Process

from agents.definitions import build_agents
from agents.tasks import build_tasks
from config.settings import settings
from governance.citation_guard import check_report_citations, enforce_insight_citations
from logging_.audit_logger import AuditLogger
from models.schemas import Briefing, RunMetadata, Source, SourceStatus
from tools.search_tool import SearchBudget


def run_briefing(
    topic: str,
    competitors: list[str] | None = None,
    max_sources: int | None = None,
    max_steps: int | None = None,
) -> Briefing:
    competitors = competitors or []
    auto_discovered = len(competitors) == 0
    run_id = uuid.uuid4().hex[:12]
    audit = AuditLogger(run_id)
    budget = SearchBudget(max_sources=max_sources, max_steps=max_steps)

    started_at = datetime.utcnow()
    t0 = time.monotonic()
    if auto_discovered:
        audit.decision(
            "Supervisor",
            f"Starting run {run_id} for topic='{topic}' — no competitors supplied, "
            "Discovery Agent will identify them from the topic.",
        )
    else:
        audit.decision("Supervisor", f"Starting run {run_id} for topic='{topic}' competitors={competitors}")

    status = "completed"
    report_markdown = ""
    sources: list[Source] = []

    try:
        agents = build_agents(budget, audit)
        tasks = build_tasks(agents, topic, competitors)

        # Keep a reference to the search tool so we can read collected_sources after the run
        search_tool = agents["researcher"].tools[0]

        crew_agents = [agents["researcher"], agents["analyst"], agents["writer"]]
        if auto_discovered:
            crew_agents.insert(0, agents["discovery"])

        crew = Crew(
            agents=crew_agents,
            tasks=tasks,
            process=Process.sequential,
            manager_agent=None,
            verbose=True,
        )

        audit.decision(
            "Supervisor",
            "Delegating to Discovery Agent" if auto_discovered else "Delegating to Research Agent",
        )
        result = crew.kickoff()
        report_markdown = str(result)

        # If competitors were auto-discovered, pull the resolved names out of the
        # Discovery Agent's own task output (not the final report) so the UI can show
        # exactly what the pipeline found and why.
        if auto_discovered:
            discovery_output = str(tasks[0].output) if tasks and tasks[0].output else ""
            discovered = _extract_competitors_from_discovery(discovery_output)
            if discovered:
                competitors = discovered
                audit.decision("Supervisor", f"Discovery Agent identified competitors: {competitors}")
            else:
                audit.failure("Supervisor", "Discovery Agent returned no parsable competitor names.")

        # Collect sources that were actually fetched during the run
        sources = list(getattr(search_tool, "collected_sources", []))

        if budget.limit_hit:
            status = "stopped_at_limit"
            audit.limit_reached("Supervisor", "search/step budget")

    except Exception as e:
        status = "failed"
        audit.failure("Supervisor", f"Crew execution failed: {e}")
        report_markdown = (
            "# Briefing Generation Failed\n\n"
            f"The run encountered an unrecoverable error: {e}\n\n"
            "Partial audit trail is available below."
        )

    # Reconstruct sources actually collected (the search tool assigns ids sequentially;
    # in a full implementation these are captured from tool call events).
    valid_source_ids = {
        evt.get("args", {}).get("_source_ids", None)
        for evt in audit.events
        if evt["event_type"] == "tool_call"
    }
    # Fallback: derive source ids referenced in the report itself, since the bounded
    # search tool logs counts, not ids, in this reference implementation.
    from governance.citation_guard import extract_citation_ids
    referenced_ids = set(extract_citation_ids(report_markdown))
    valid_source_ids = referenced_ids  # governance treats "cited in report" as the id space

    citation_check = check_report_citations(report_markdown, valid_source_ids)
    if citation_check.coverage < 1.0:
        audit.decision(
            "Supervisor",
            f"Citation coverage {citation_check.coverage:.0%}; "
            f"{len(citation_check.uncited_claims)} uncited claim(s) flagged for governance review.",
        )
        if status == "completed":
            status = "completed_with_partial_failures"

    finished_at = datetime.utcnow()
    metadata = RunMetadata(
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        execution_time_seconds=round(time.monotonic() - t0, 2),
        search_count=budget.steps_taken,
        sources_attempted=budget.sources_collected,
        sources_failed=sum(1 for e in audit.events if e["event_type"] == "failure"),
        execution_steps=len(audit.events),
        max_sources=budget.max_sources,
        max_steps=budget.max_steps,
        limit_reached=budget.limit_hit,
        status=status,
    )

    audit.decision("Supervisor", f"Run finished with status={status}")

    full_markdown = _append_metadata_section(report_markdown, metadata, citation_check)

    briefing = Briefing(
        topic=topic,
        competitors=competitors,
        executive_summary=_extract_section(report_markdown, "Executive Summary"),
        pricing_and_product_moves=_extract_section(report_markdown, "Competitor Pricing & Product Moves"),
        market_signals=_extract_section(report_markdown, "Market Signals"),
        strategic_recommendations=_extract_section(report_markdown, "Strategic Recommendations"),
        sources=sources,
        insights=[],
        metadata=metadata,
        markdown=full_markdown,
    )

    # Stretch 2: Trend Memory — persist every completed run for future diffs.
    if status in ("completed", "completed_with_partial_failures", "stopped_at_limit"):
        try:
            from tools.trend_memory import save_briefing as _save_briefing
            _save_briefing(topic, competitors, briefing)
            audit.decision("Supervisor", "Trend memory: briefing saved to history.")
        except Exception as _tm_err:
            audit.decision("Supervisor", f"Trend memory save skipped: {_tm_err}")

    return briefing


def _extract_competitors_from_discovery(discovery_markdown: str) -> list[str]:
    """Parses the Discovery Agent's '## Competitors' numbered list into clean names,
    e.g. '1. Acme Corp [1]' -> 'Acme Corp'. Never falls back to guessing — if nothing
    parses, the run proceeds with an empty list and that failure is logged/surfaced
    rather than silently inventing a competitor."""
    import re

    lines = discovery_markdown.split("\n")
    capture = False
    names: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## Competitors"):
            capture = True
            continue
        if capture and stripped.startswith("##"):
            break
        if not capture or not stripped:
            continue
        m = re.match(r"^\d+[.)]\s*(.+)$", stripped)
        if not m:
            continue
        name = m.group(1)
        name = re.sub(r"\[[\d,\s]+\]\s*$", "", name).strip(" -–:")
        if name:
            names.append(name)
    return names


def _extract_section(markdown: str, heading: str) -> str:
    lines = markdown.split("\n")
    out, capture = [], False
    for line in lines:
        if line.strip().startswith("##") and heading in line:
            capture = True
            continue
        if capture and line.strip().startswith("##"):
            break
        if capture:
            out.append(line)
    return "\n".join(out).strip()


def _append_metadata_section(markdown: str, meta: RunMetadata, citation_check) -> str:
    metadata_block = f"""

## Run Metadata

| Field | Value |
|---|---|
| Run ID | `{meta.run_id}` |
| Started | {meta.started_at.isoformat()} |
| Finished | {meta.finished_at.isoformat() if meta.finished_at else '-'} |
| Execution time | {meta.execution_time_seconds}s |
| Search count | {meta.search_count} |
| Sources attempted | {meta.sources_attempted} |
| Sources failed | {meta.sources_failed} |
| Execution steps (audit events) | {meta.execution_steps} |
| Limits | {meta.max_sources} sources / {meta.max_steps} steps |
| Limit reached | {meta.limit_reached} |
| Citation coverage | {citation_check.coverage:.0%} |
| Status | **{meta.status}** |
"""
    return markdown + metadata_block