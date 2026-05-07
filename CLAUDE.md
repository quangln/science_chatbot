# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
# 1. Create and activate the virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies (exact pinned versions)
pip install -r requirements.lock

# 3. Install the project itself in editable mode (enables the science-chatbot CLI command)
pip install -e .

# 4. Configure your API key
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

## Running the tool

```
python main.py composition "quantum entanglement"
python main.py search "large language models" --max-results 5
python main.py summarize 2301.07041
python main.py litreview "transformer neural networks" --max-papers 10
```

`summarize` accepts bare IDs, versioned IDs (`2301.07041v2`), `arxiv:` prefixes, and full `https://arxiv.org/abs/` URLs.

## Running the tests

```bash
pytest tests/
```

## Architecture

Everything lives in `main.py`. The four subcommands map directly to four functions:

- `generate_composition(topic)` — pure Claude call, no arxiv
- `search_papers(topic, max_results)` — pure arxiv search, no Claude
- `summarize_paper(paper_id)` — arxiv fetch → Claude summarization
- `generate_literature_review(topic, max_papers)` — arXiv + Semantic Scholar fetch → Claude literature review

All Claude calls use `claude-opus-4-7` with `thinking: {"type": "adaptive"}` and an ephemeral cache on the system prompt. Both Claude functions stream output token-by-token via `client.messages.stream`.

## Dependency management

- `pyproject.toml` — canonical project metadata and loose dependency specs
- `requirements.lock` — exact pinned versions for reproducible installs (generated via `pip freeze`)
- `requirements.txt` — kept for reference; `requirements.lock` is the install source of truth
