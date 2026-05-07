# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```
uv pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # required for Claude calls
```

## Running the tool

```
python main.py composition "quantum entanglement"
python main.py search "large language models" --max-results 5
python main.py summarize 2301.07041
```

`summarize` accepts bare IDs, versioned IDs (`2301.07041v2`), `arxiv:` prefixes, and full `https://arxiv.org/abs/` URLs.

## Architecture

Everything lives in `main.py`. The three subcommands map directly to three functions:

- `generate_composition(topic)` — pure Claude call, no arxiv
- `search_papers(topic, max_results)` — pure arxiv search, no Claude
- `summarize_paper(paper_id)` — arxiv fetch → Claude summarization

All Claude calls use `claude-opus-4-7` with `thinking: {"type": "adaptive"}` and an ephemeral cache on the system prompt. Both Claude functions stream output token-by-token via `client.messages.stream`.
