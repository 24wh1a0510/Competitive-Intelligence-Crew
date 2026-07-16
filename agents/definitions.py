"""CrewAI Agent definitions: Supervisor, Research, Analyst, Writer.

The Supervisor is realized as CrewAI's manager/process=hierarchical orchestrator plus
an explicit SearchBudget + AuditLogger it hands to the other agents, since CrewAI's
manager agent alone does not enforce hard numeric limits or write an audit trail.
"""
from __future__ import annotations

from crewai import Agent, LLM

from config.settings import settings
from logging_.audit_logger import AuditLogger
from tools.search_tool import BoundedWebSearchTool, SearchBudget


def get_llm() -> LLM:
    if settings.openrouter_api_key:
        model_name = settings.openrouter_model
        if not model_name.startswith("openrouter/"):
            model_name = f"openrouter/{model_name}"
        return LLM(
            model=model_name,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            max_retries=settings.llm_max_retries,
            timeout=settings.llm_timeout,
        )
    if settings.openai_api_key:
        return LLM(
            model=f"openai/{settings.openai_model}",
            api_key=settings.openai_api_key,
            max_retries=settings.llm_max_retries,
            timeout=settings.llm_timeout,
        )
    raise RuntimeError("No LLM provider configured. Set OPENROUTER_API_KEY or OPENAI_API_KEY in .env.")


def build_agents(budget: SearchBudget, audit: AuditLogger) -> dict[str, Agent]:
    llm = get_llm()
    search_tool = BoundedWebSearchTool(budget=budget, audit=audit, collected_sources=[])

    supervisor = Agent(
        role="Supervisor",
        goal=(
            "Orchestrate Research, Analyst, and Writer agents to produce a governed, "
            "cited weekly competitive intelligence briefing. Enforce the run's maximum "
            f"of {budget.max_sources} sources and {budget.max_steps} execution steps. "
            "If any agent fails or a limit is hit, log it and ensure the pipeline still "
            "produces the best possible partial report rather than crashing."
        ),
        backstory=(
            "A meticulous strategy-operations lead who has run dozens of research "
            "sprints and never lets a single flaky source derail a deliverable."
        ),
        allow_delegation=True,
        verbose=True,
        llm=llm,
    )

    discovery = Agent(
        role="Competitor Discovery Agent",
        goal=(
            "Given only a market/topic name, identify the 3-6 most relevant real, "
            "currently-operating companies competing in that market. Use the "
            "bounded_web_search tool with queries like '<topic> top companies 2026' or "
            "'<topic> market leaders' or '<topic> vs' to find them. Only include a "
            "company if you found it named in actual search results — never invent a "
            "company name from general knowledge alone. For each company, record which "
            "source ID(s) support including it. Output a numbered list of company names "
            "only (no descriptions needed) plus a ## Source Index in the same "
            "'[id] Title | URL' format the Research Agent uses, so the reasoning is "
            "auditable."
        ),
        backstory=(
            "A market-mapping specialist who scans industry roundups, 'X vs Y vs Z' "
            "comparison articles, and analyst reports to figure out who actually "
            "competes in a space — without ever assuming a name that isn't confirmed "
            "in a live source."
        ),
        tools=[search_tool],
        allow_delegation=False,
        verbose=True,
        llm=llm,
    )

    researcher = Agent(
        role="Research Agent",
        goal=(
            "Find recent, credible information on each competitor's pricing changes, "
            "product launches, partnerships, acquisitions, funding, and broader market "
            "trends. For EVERY source you use, record its exact integer ID and its exact "
            "URL from the tool output. Your output MUST include a ## Source Index section "
            "listing every source as: [id] Title | URL. "
            "If a source fails or times out, skip it — never stop the whole run."
        ),
        backstory=(
            "A former equity-research analyst turned OSINT specialist, fast at scanning "
            "search results for what actually matters to a VP of Strategy."
        ),
        tools=[search_tool],
        allow_delegation=False,
        verbose=True,
        llm=llm,
    )

    analyst = Agent(
        role="Analyst Agent",
        goal=(
            "Compare competitors using only the Research Agent's findings. Identify "
            "pricing changes, product updates, market signals, risks, and opportunities. "
            "Deduplicate overlapping findings. Label single-weak-source claims "
            "'Needs Verification'. Keep every original source ID. "
            "IMPORTANT: reproduce the Research Agent's ## Source Index verbatim at the "
            "end of your output so the Writer can build accurate citations."
        ),
        backstory=(
            "A skeptical market analyst who double-checks everything and never ships "
            "an unverified claim to leadership."
        ),
        allow_delegation=False,
        verbose=True,
        llm=llm,
    )

    writer = Agent(
        role="Writer Agent",
        goal=(
            "Turn the Analyst Agent's findings into a polished weekly briefing. "
            "Every factual sentence ends with a bracketed citation [id]. "
            "The ## Sources & Citations section MUST list each source as "
            "[id] Title — URL, where the URL is copied VERBATIM from the ## Source Index "
            "in the Analyst's output (the part after the | character). "
            "Never write 'URL needs verification' — if a URL is missing write "
            "'URL not retrieved'. Never invent URLs."
        ),
        backstory=(
            "A former McKinsey communications lead known for briefs that executives "
            "actually read to the end, with every claim traceable to a real source."
        ),
        allow_delegation=False,
        verbose=True,
        llm=llm,
    )

    return {
        "supervisor": supervisor,
        "discovery": discovery,
        "researcher": researcher,
        "analyst": analyst,
        "writer": writer,
    }