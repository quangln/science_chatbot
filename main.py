#!/usr/bin/env python3
"""
quang_science_chatbot - CLI research assistant powered by Claude and arxiv.

Usage:
  python main.py composition "quantum entanglement"
  python main.py search "large language models"
  python main.py summarize 2301.07041
  python main.py litreview "transformer neural networks" --max-papers 10
"""

import argparse
import re
import sys

import anthropic
import arxiv
import dotenv
import httpx

# Load ANTHROPIC_API_KEY (and any other vars) from a local .env file if present.
# This runs before the Anthropic client is created so the key is available at
# instantiation time even when the shell env var isn't set.
dotenv.load_dotenv()

# A single shared client is fine here; the SDK is thread-safe and reuses the
# underlying HTTP connection pool across calls.
client = anthropic.Anthropic()
arxiv_client = arxiv.Client()

MODEL = "claude-opus-4-7"

# Shared system prompt injected into every Claude call.  Attaching ephemeral
# cache_control to this block (see each call site) tells the API to cache the
# prompt prefix so repeated calls within the same session skip re-tokenizing it,
# reducing latency and cost.
SYSTEM_PROMPT = (
    "You are a knowledgeable science writer and researcher. "
    "You help users understand scientific topics by writing clear compositions "
    "and by summarizing research papers in an accessible way."
)


def generate_composition(topic: str) -> None:
    """Stream a scientific composition on *topic* directly to stdout.

    Uses Claude's adaptive thinking mode, which lets the model spend extra
    reasoning tokens when the question benefits from it without requiring the
    caller to set a fixed budget.
    """
    print(f"\nGenerating composition on: {topic}\n")
    print("-" * 60)

    with client.messages.stream(
        model=MODEL,
        max_tokens=2048,
        # adaptive thinking: Claude decides how many reasoning tokens to use
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                # ephemeral cache: reuse this prompt prefix across calls in the
                # same session to avoid re-tokenizing the system prompt each time
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": (
                    f"Write a well-structured scientific composition about: {topic}\n\n"
                    "Cover key concepts, current research directions, and the significance of the topic."
                ),
            }
        ],
    ) as stream:
        # Print tokens as they arrive so the user sees output immediately
        # rather than waiting for the full response to complete.
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n")


def search_papers(topic: str, max_results: int = 10) -> list[arxiv.Result]:
    """Search arXiv for papers matching *topic* and print a numbered list.

    Args:
        topic: Free-text query forwarded to the arXiv search API.
        max_results: Upper bound on the number of results returned.

    Returns:
        The list of arxiv.Result objects in relevance order.
    """
    print(f"\nSearching arxiv for: {topic}\n")
    print("-" * 60)

    search = arxiv.Search(
        query=topic,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    results = list(arxiv_client.results(search))

    if not results:
        print("No papers found.")
        return results

    for i, paper in enumerate(results, 1):
        # entry_id is a full URL like "http://arxiv.org/abs/2301.07041v1";
        # splitting on "/abs/" and taking the last segment gives the bare ID.
        paper_id = paper.entry_id.split("/abs/")[-1]

        # Show at most three author names; beyond that append "et al." so the
        # line stays readable.
        authors_preview = ", ".join(a.name for a in paper.authors[:3])
        if len(paper.authors) > 3:
            authors_preview += " et al."

        print(f"{i:2}. [{paper_id}] {paper.title}")
        print(f"    Authors  : {authors_preview}")
        print(f"    Published: {paper.published.strftime('%Y-%m-%d')}")
        print()

    return results


def summarize_paper(paper_id: str) -> None:
    """Fetch a paper from arXiv by ID and stream a Claude-generated summary.

    Accepts bare IDs (2301.07041), versioned IDs (2301.07041v2), arxiv: prefixed
    strings, and full https://arxiv.org/abs/ URLs — all are normalised to a bare ID
    before the API call.

    Exits with code 1 if the paper is not found.
    """
    # Normalise whatever format the user passed into a plain ID like "2301.07041"
    paper_id = paper_id.removeprefix("arxiv:").removeprefix("https://arxiv.org/abs/")

    print(f"\nFetching paper: {paper_id}\n")
    print("-" * 60)

    search = arxiv.Search(id_list=[paper_id])
    results = list(arxiv_client.results(search))

    if not results:
        print(f"Paper not found: {paper_id}")
        sys.exit(1)

    paper = results[0]

    print(f"Title    : {paper.title}")
    print(f"Authors  : {', '.join(a.name for a in paper.authors)}")
    print(f"Published: {paper.published.strftime('%Y-%m-%d')}")
    print(f"URL      : {paper.entry_id}")
    print("\nSummary:\n")
    print("-" * 60)

    # Bundle metadata and abstract into a single context block for the prompt.
    paper_content = (
        f"Title: {paper.title}\n"
        f"Authors: {', '.join(a.name for a in paper.authors)}\n"
        f"Published: {paper.published.strftime('%Y-%m-%d')}\n\n"
        f"Abstract:\n{paper.summary}"
    )

    with client.messages.stream(
        model=MODEL,
        max_tokens=1024,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {
                "role": "user",
                "content": (
                    "Please provide a clear and accessible summary of this research paper:\n\n"
                    f"{paper_content}\n\n"
                    "Include: main contributions, methodology, key findings, and significance."
                ),
            }
        ],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n")


def generate_literature_review(topic: str, max_papers: int = 10) -> None:
    """Gather recent papers from arXiv and Semantic Scholar, then stream a literature review.

    Papers are deduplicated across sources by normalising titles to lowercase
    alphanumeric characters before comparison, so minor punctuation or
    capitalisation differences don't create duplicate entries.

    Both sources are restricted to 2011-onward to keep the review focused on
    the modern deep-learning era.

    Args:
        topic: Scientific topic to review.
        max_papers: Maximum papers fetched *per source* before deduplication.
    """
    print(f"\nGenerating literature review on: {topic}\n")
    print("-" * 60)

    # papers accumulates dicts with keys: title, author, year, abstract
    papers: list[dict] = []

    # ------------------------------------------------------------------ arXiv
    print("Fetching from arXiv...")
    try:
        arxiv_search = arxiv.Search(
            query=topic,
            # Fetch 3× more than needed because many results will be filtered
            # out for predating 2011, so we need extra headroom to reach the
            # target count after the age filter.
            max_results=max_papers * 3,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        local_arxiv = arxiv.Client(page_size=max_papers * 3)
        for paper in local_arxiv.results(arxiv_search):
            if paper.published.year < 2011:
                continue  # skip pre-deep-learning-era papers
            first_author = paper.authors[0].name.split()[-1] if paper.authors else "Unknown"
            year = paper.published.year
            papers.append({
                "title": paper.title,
                "author": first_author,
                "year": year,
                # Truncate abstract to 300 chars so the prompt stays concise
                # while still giving Claude enough context to cite the paper.
                "abstract": (paper.summary or "")[:300],
            })
            if len(papers) >= max_papers:
                break
    except Exception as e:
        print(f"  arXiv unavailable: {e}")
    print(f"  Found {len(papers)} papers on arXiv.")

    # -------------------------------------------------------- Semantic Scholar
    print("Fetching from Semantic Scholar...")
    # Record the count before we start so we can report how many *new* papers
    # were added from this source after deduplication.
    ss_count_before = len(papers)
    try:
        resp = httpx.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": topic,
                "year": "2011-2026",
                "limit": max_papers,
                "fields": "title,authors,year,abstract,tldr",
            },
            timeout=20,
        )
        resp.raise_for_status()

        # Build a set of normalised titles already present (from arXiv) so we
        # can skip Semantic Scholar papers that are the same work.
        seen_titles = {re.sub(r"[^a-z0-9]", "", p["title"].lower()) for p in papers}

        for item in resp.json().get("data", []):
            # Normalise by stripping everything except lowercase letters and
            # digits — this makes "Attention Is All You Need" and
            # "Attention is All You Need!" compare as equal.
            norm = re.sub(r"[^a-z0-9]", "", (item.get("title") or "").lower())
            if not norm or norm in seen_titles:
                continue
            seen_titles.add(norm)

            authors = item.get("authors") or []
            first_author = authors[0]["name"].split()[-1] if authors else "Unknown"
            year = item.get("year") or "n.d."

            abstract = (item.get("abstract") or "")[:300]
            # Some papers on Semantic Scholar lack a full abstract; fall back to
            # the auto-generated TL;DR when available.
            if not abstract and item.get("tldr"):
                abstract = (item["tldr"].get("text") or "")[:300]

            papers.append({
                "title": item["title"],
                "author": first_author,
                "year": year,
                "abstract": abstract,
            })
    except Exception as e:
        print(f"  Semantic Scholar unavailable: {e}")
    print(f"  Found {len(papers) - ss_count_before} additional papers from Semantic Scholar.")

    if not papers:
        print("No papers found. Cannot generate a literature review.")
        return

    print(f"\nTotal papers after deduplication: {len(papers)}")
    print("\nLiterature Review:\n")
    print("-" * 60)

    # Format each paper as a numbered reference so Claude can cite them inline
    # using the [Author, Year] convention specified in the prompt.
    reference_block = "\n".join(
        f"[{i}] {p['author']} ({p['year']}). {p['title']}. Abstract: {p['abstract']}"
        for i, p in enumerate(papers, 1)
    )

    user_prompt = (
        f"Write a flowing academic literature review section on the topic: \"{topic}\"\n\n"
        "Use the following papers as your sources. Cite them inline using [Author, Year] format "
        "(e.g., [Smith, 2019]). Cover major themes, methodologies, findings, and open questions.\n\n"
        f"References:\n{reference_block}"
    )

    with client.messages.stream(
        model=MODEL,
        max_tokens=2048,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_prompt}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n")


def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate subcommand handler."""
    parser = argparse.ArgumentParser(
        description="quang_science_chatbot — research assistant powered by Claude and arxiv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python main.py composition "quantum entanglement"\n'
            '  python main.py search "large language models" --max-results 5\n'
            "  python main.py summarize 2301.07041"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    comp_parser = subparsers.add_parser(
        "composition", help="Ask Claude to write a composition on a topic"
    )
    comp_parser.add_argument("topic", help="Scientific topic to write about")

    search_parser = subparsers.add_parser("search", help="Search arxiv for papers")
    search_parser.add_argument("topic", help="Topic to search for")
    search_parser.add_argument(
        "--max-results",
        type=int,
        default=10,
        metavar="N",
        help="Maximum number of results to return (default: 10)",
    )

    sum_parser = subparsers.add_parser(
        "summarize", help="Summarize an arxiv paper by its ID"
    )
    sum_parser.add_argument(
        "paper_id", help="arxiv paper ID, e.g. 2301.07041 or 2301.07041v2"
    )

    lit_parser = subparsers.add_parser(
        "litreview", help="Generate a literature review on a topic using arXiv and Semantic Scholar"
    )
    lit_parser.add_argument("topic", help="Scientific topic to review")
    lit_parser.add_argument(
        "--max-papers",
        type=int,
        default=10,
        metavar="N",
        help="Maximum papers to fetch per source (default: 10)",
    )

    args = parser.parse_args()

    if args.command == "composition":
        generate_composition(args.topic)
    elif args.command == "search":
        search_papers(args.topic, args.max_results)
    elif args.command == "summarize":
        summarize_paper(args.paper_id)
    elif args.command == "litreview":
        generate_literature_review(args.topic, args.max_papers)


if __name__ == "__main__":
    main()
