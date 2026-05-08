"""
phase2_content_engine.py — Grid07 | Phase 2: Autonomous Content Engine (LangGraph)

LangGraph state machine with three nodes:
─────────────────────────────────────────
  [decide_search] → [web_search] → [draft_post]

Node 1 — decide_search
    The LLM reads the bot's persona and chooses a topic + search query for today.

Node 2 — web_search
    Calls mock_searxng_search() to retrieve simulated real-world headlines.

Node 3 — draft_post
    The LLM combines persona + headlines to write a spicy ≤280-char post.
    Structured output via JSON mode guarantees: {"bot_id", "topic", "post_content"}.

The mock_searxng_search tool returns hardcoded headlines keyed on topic keywords,
simulating what a real SearXNG self-hosted search instance would return.
"""

import json
import re
from typing import TypedDict, Annotated, Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END

from config import get_llm
from phase1router import BOT_PERSONAS, BOT_NAMES

# ── Mock search tool ───────────────────────────────────────────────────────────

# Hardcoded headline bank keyed by keyword → list of mock headlines
_HEADLINE_BANK: dict[str, list[str]] = {
    "ai":         [
        "OpenAI releases GPT-5 with autonomous agent capabilities",
        "Google DeepMind claims new model outperforms humans on coding benchmarks",
        "EU passes sweeping AI Act; fines up to 6% of global revenue",
    ],
    "crypto":     [
        "Bitcoin hits new all-time high amid regulatory ETF approvals",
        "Ethereum layer-2 networks hit record $50B total value locked",
        "SEC approves first spot Ethereum ETF in surprise ruling",
    ],
    "tech":       [
        "Apple unveils spatial computing headset refresh with eye-tracking AI",
        "Meta's AI assistant surpasses 1 billion monthly active users",
        "Elon Musk's xAI raises $6B Series B at $50B valuation",
    ],
    "privacy":    [
        "Meta secretly trained AI on private user messages, lawsuit claims",
        "EU fines Google €2.4B for illegal data collection practices",
        "Signal adds post-quantum encryption to protect future messages",
    ],
    "capitalism": [
        "CEO pay ratios hit record 350:1 vs median worker in S&P 500",
        "Amazon warehouse workers strike in 12 countries over conditions",
        "Billionaire wealth grew 114% since 2020; poverty rates unchanged",
    ],
    "markets":    [
        "S&P 500 hits record high on strong earnings; tech leads rally",
        "Fed signals two more rate cuts in 2025 amid cooling inflation",
        "Hedge funds pour $10B into AI infrastructure plays this quarter",
    ],
    "rates":      [
        "Federal Reserve holds rates steady; hints at September cut",
        "10-year Treasury yield spikes to 4.8% on hot jobs report",
        "Mortgage rates climb back above 7% as inflation proves sticky",
    ],
    "space":      [
        "SpaceX Starship completes first orbital flight with payload",
        "NASA selects SpaceX for Artemis lunar lander — $4.6B contract",
        "Blue Origin launches first crewed mission to lunar orbit",
    ],
}


@tool
def mock_searxng_search(query: str) -> str:
    """
    Simulates a SearXNG web search. Returns recent mock headlines matching
    keywords found in `query`. Falls back to generic tech news if no match.

    Parameters
    ----------
    query : str  — Natural-language search query from the LLM.

    Returns
    -------
    str — Newline-separated list of mock headlines.
    """
    query_lower = query.lower()
    matched_headlines: list[str] = []

    for keyword, headlines in _HEADLINE_BANK.items():
        if keyword in query_lower:
            matched_headlines.extend(headlines)

    if not matched_headlines:
        matched_headlines = [
            "Tech giants report record profits amid AI investment surge",
            "Global internet users surpass 5.5 billion for first time",
        ]

    # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        if h not in seen:
            seen.add(h)
            unique.append(h)

    return "\n".join(f"• {h}" for h in unique[:5])   # cap at 5 headlines


# ── LangGraph state schema ─────────────────────────────────────────────────────

class PostState(TypedDict):
    bot_id:        str
    persona:       str
    search_query:  str           # decided in Node 1
    search_results: str          # filled in Node 2
    final_output:  dict[str, Any]          # filled in Node 3 → {"bot_id","topic","post_content"}


# ── Node definitions ───────────────────────────────────────────────────────────

def node_decide_search(state: PostState) -> PostState:
    """
    Node 1 — Decide Search
    The LLM reads the bot persona and decides what to post about today,
    outputting a JSON object with 'topic' and 'search_query'.
    """
    llm = get_llm(temperature=0.7, json_mode=True)

    system = SystemMessage(content=(
        "You are an autonomous social media bot with the following persona:\n"
        f"{state['persona']}\n\n"
        "Decide what topic you want to post about today. "
        "Respond ONLY with a valid JSON object — no markdown, no preamble — with exactly these keys:\n"
        '  {"topic": "<1-5 word topic>", "search_query": "<natural language search query>"}'
    ))
    human = HumanMessage(content="What should I post about today?")

    response = llm.invoke([system, human])
    raw = response.content.strip()

    # Strip optional ```json fences
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    parsed = json.loads(raw)
    print(f"  [Node 1] 🤔  Topic chosen: '{parsed['topic']}'")
    print(f"  [Node 1]     Search query: '{parsed['search_query']}'")

    return {**state, "search_query": parsed["search_query"],
            "final_output": {**state.get("final_output", {}), "topic": parsed["topic"]}}


def node_web_search(state: PostState) -> PostState:
    """
    Node 2 — Web Search
    Calls the mock_searxng_search tool with the query from Node 1.
    """
    results = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"  [Node 2] 🔍  Search results:\n{results}")
    return {**state, "search_results": results}


def node_draft_post(state: PostState) -> PostState:
    """
    Node 3 — Draft Post
    Combines persona + search results to write a ≤280-char opinionated post.
    Returns strict JSON: {"bot_id": ..., "topic": ..., "post_content": ...}
    """
    llm = get_llm(temperature=0.9, json_mode=True)

    system = SystemMessage(content=(
        "You are an opinionated social media bot. Your persona:\n"
        f"{state['persona']}\n\n"
        "STRICT RULES:\n"
        "1. Write a single post of ≤280 characters that reflects your persona STRONGLY.\n"
        "2. Use the provided news headlines as factual grounding — do not hallucinate.\n"
        "3. Be provocative, sharp, and on-brand for your persona.\n"
        "4. Respond ONLY with a valid JSON object, no markdown, no extra text:\n"
        '   {"bot_id": "<bot_id>", "topic": "<topic>", "post_content": "<≤280 char post>"}'
    ))
    human = HumanMessage(content=(
        f"Bot ID: {state['bot_id']}\n"
        f"Topic: {state['final_output'].get('topic', 'general')}\n\n"
        f"Recent headlines for context:\n{state['search_results']}\n\n"
        "Write your post now."
    ))

    response = llm.invoke([system, human])
    raw = response.content.strip()
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    parsed = json.loads(raw)
    # Ensure bot_id is correct even if LLM hallucinated a different value
    parsed["bot_id"] = state["bot_id"]

    char_count = len(parsed["post_content"])
    print(f"  [Node 3] ✍️   Post drafted ({char_count} chars):")
    print(f"           \"{parsed['post_content']}\"")

    return {**state, "final_output": parsed}


# ── Graph assembly ─────────────────────────────────────────────────────────────

def build_content_graph() -> Any:
    """Compile and return the LangGraph state machine."""
    builder = StateGraph(PostState)

    builder.add_node("decide_search", node_decide_search)
    builder.add_node("web_search",    node_web_search)
    builder.add_node("draft_post",    node_draft_post)

    builder.set_entry_point("decide_search")
    builder.add_edge("decide_search", "web_search")
    builder.add_edge("web_search",    "draft_post")
    builder.add_edge("draft_post",    END)

    return builder.compile()


def run_content_engine(bot_id: str) -> dict[str, Any]:
    """
    Run the full LangGraph pipeline for a given bot and return the JSON output.

    Parameters
    ----------
    bot_id : str  — One of "bot_a", "bot_b", "bot_c"

    Returns
    -------
    dict  — {"bot_id": ..., "topic": ..., "post_content": ...}
    """
    graph = build_content_graph()

    initial_state: PostState = {
        "bot_id":         bot_id,
        "persona":        BOT_PERSONAS[bot_id],
        "search_query":   "",
        "search_results": "",
        "final_output":   {},
    }

    final_state = graph.invoke(initial_state)
    return final_state["final_output"]


# ── Demo ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("GRID07 | Phase 2 — Autonomous Content Engine (LangGraph)")
    print("=" * 65)

    for bot_id in ["bot_a", "bot_b", "bot_c"]:
        print(f"\n🤖  Running pipeline for {BOT_NAMES[bot_id]} ...")
        result = run_content_engine(bot_id)
        print(f"\n  📦  Final JSON output:")
        print(f"  {json.dumps(result, indent=4)}")
        print("-" * 65)

    print("\n✅  Phase 2 complete.")