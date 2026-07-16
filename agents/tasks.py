"""CrewAI Task definitions wiring the Supervisor -> [Discovery] -> Research -> Analyst
-> Writer flow. Discovery only runs when the caller doesn't already supply a
competitor list, so the pipeline is genuinely multi-agent even when the user only
knows the topic and not who they're up against."""
from __future__ import annotations

from crewai import Agent, Task


def build_tasks(agents: dict[str, Agent], topic: str, competitors: list[str]) -> list[Task]:
    tasks: list[Task] = []
    discovery_task: Task | None = None

    if not competitors:
        discovery_task = Task(
            description=(
                f"Identify the 3-6 most relevant real, currently-operating competitors "
                f"in the '{topic}' market.\n\n"
                "STRICT RULES:\n"
                "1. Use the bounded_web_search tool with short queries like "
                f"'{topic} top companies 2026', '{topic} market leaders', "
                f"'{topic} competitors comparison'.\n"
                "2. Only include a company name that actually appears in a search "
                "result — never rely on general knowledge alone.\n"
                "3. Stop immediately if the tool returns SEARCH_BUDGET_EXHAUSTED.\n\n"
                "OUTPUT FORMAT — you MUST produce both sections below:\n\n"
                "## Competitors\n"
                "A numbered list of company names only, one per line, each ending "
                "with the supporting source id(s) in brackets, e.g.:\n"
                "1. Acme Corp [1]\n\n"
                "## Source Index\n"
                "List every source used, one per line, EXACTLY as:\n"
                "[<id>] <title> | <URL>\n"
                "Copy the URL character-for-character from the tool output."
            ),
            expected_output=(
                "Two sections:\n"
                "## Competitors — numbered list of real company names, each with [source_id].\n"
                "## Source Index — every source as: [id] Title | https://exact-url"
            ),
            agent=agents["discovery"],
        )
        tasks.append(discovery_task)

    comp_list = ", ".join(competitors) if competitors else (
        "the competitors identified in the Discovery Agent's ## Competitors section above "
        "(use those exact company names — do not invent others)"
    )
    first = competitors[0] if competitors else "the first discovered competitor"
    last = competitors[-1] if competitors else "the last discovered competitor"

    research_context = [discovery_task] if discovery_task else []

    research_task = Task(
        description=(
            f"Research the following competitors ONLY in the '{topic}' market: {comp_list}.\n\n"
            "STRICT RULES:\n"
            f"1. Every finding MUST be about one of these competitors: {comp_list}.\n"
            "   Do NOT include facts about unrelated markets or other companies.\n"
            "2. Use the bounded_web_search tool with SHORT, FOCUSED queries.\n"
            f"   Examples: '{first} pricing 2026', '{first} product launch 2026',\n"
            f"   '{last} funding 2026'. One topic per competitor. Max 8 words per query.\n"
            "3. Stop immediately if the tool returns SEARCH_BUDGET_EXHAUSTED.\n"
            "4. Source IDs continue from where the Discovery Agent (if any) left off —\n"
            "   never reuse an id number that already appears in an earlier ## Source Index.\n\n"
            "OUTPUT FORMAT — you MUST produce both sections below:\n\n"
            "## Findings\n"
            "One bullet per finding:\n"
            f"- {first}: <exact finding> [<id>]\n\n"
            "## Source Index\n"
            "List every source used, one per line, EXACTLY as:\n"
            "[<id>] <title> | <URL>\n"
            "Copy the URL character-for-character from the tool output. No paraphrasing."
        ),
        expected_output=(
            "Two sections:\n"
            "## Findings — bullets with [source_id] after each fact.\n"
            "## Source Index — every source as: [id] Title | https://exact-url\n"
            "The Source Index must contain every ID referenced in Findings."
        ),
        agent=agents["researcher"],
        context=research_context,
    )
    tasks.append(research_task)

    analysis_task = Task(
        description=(
            f"Analyse the Research Agent's findings for the '{topic}' market.\n\n"
            "STRICT RULES:\n"
            "1. Use ONLY facts from the Research Agent's ## Findings — no new information.\n"
            "2. Every claim must carry its original integer source ID(s) in brackets.\n"
            f"3. Only reference competitors in this list: {comp_list}.\n"
            "4. Label single-weak-source claims 'Needs Verification'.\n"
            "5. Remove duplicate findings.\n"
            "6. PRESERVE the ## Source Index from the Research Agent's output unchanged\n"
            "   at the end of your response — the Writer needs it. If a Discovery Agent\n"
            "   ## Source Index also exists, merge both into one combined list with no\n"
            "   duplicate ids."
        ),
        expected_output=(
            "Structured analysis: Pricing/Product, Market Signals, Risks, Opportunities.\n"
            "Every bullet has [source_id]. Weak claims labeled 'Needs Verification'.\n"
            "## Source Index (merged) is reproduced verbatim at the end."
        ),
        agent=agents["analyst"],
        context=[research_task] + ([discovery_task] if discovery_task else []),
    )
    tasks.append(analysis_task)

    writing_task = Task(
        description=(
            f"Write the final Weekly Competitive Intelligence Briefing.\n\n"
            f"Topic: {topic}\n"
            f"Competitors: {comp_list}\n\n"
            "REQUIRED HEADINGS (use exactly these):\n"
            "  ## Executive Summary\n"
            "  ## Competitor Pricing & Product Moves\n"
            "  ## Market Signals\n"
            "  ## Strategic Recommendations\n"
            "  ## Sources & Citations\n\n"
            "CITATION RULES:\n"
            "1. Every factual sentence ends with [id] or [id1, id2] from the research.\n"
            "2. If no source ID exists for a claim, write 'Needs Verification' instead.\n"
            "3. Build ## Sources & Citations from the ## Source Index in the Analyst's\n"
            "   output. Format each entry EXACTLY as:\n"
            "   [<id>] <title> — <URL>\n"
            "   The URL must be the EXACT URL from the Source Index (after the | character).\n"
            "   If a source ID has no URL in the Source Index, write 'URL not retrieved'\n"
            "   — never write 'URL needs verification' or invent a URL.\n"
            "4. If competitors were auto-discovered rather than user-supplied, add one\n"
            "   sentence at the very top of the Executive Summary noting that the\n"
            "   competitor list was automatically identified, with its source id(s).\n"
            "5. Do NOT add a Run Metadata section.\n\n"
            "CONTENT RULES:\n"
            f"- Cover ONLY {topic} and the listed competitors. No off-topic market data.\n"
            "- Strategic Recommendations must cite at least one source ID each.\n"
        ),
        expected_output=(
            "Complete Markdown report with all five ## headings.\n"
            "Every factual sentence: ends with [id] or 'Needs Verification'.\n"
            "## Sources & Citations: [id] Title — https://url-from-source-index\n"
            "No 'URL needs verification'. No invented URLs."
        ),
        agent=agents["writer"],
        context=[research_task, analysis_task] + ([discovery_task] if discovery_task else []),
    )
    tasks.append(writing_task)

    return tasks