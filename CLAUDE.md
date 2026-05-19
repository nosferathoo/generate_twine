# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A research tool that generates complete branching interactive fiction in Twine/Twee format using a local LLM (via Ollama), then iteratively repairs the narrative graph until it is structurally sound. The core contribution is a **symmetry-aware** framework: state is encoded directly in passage names as structured tokens, enabling formal graph-level detection and repair of cross-branch inconsistencies.

Published in *Symmetry* 18(1), 113 (2026). DOI: 10.3390/sym18010113.

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com) running locally on port 11434
- At least one Ollama model pulled (e.g. `deepseek-v3.1:671b-cloud`)
- `pip install -r requirements.txt` (only `requests>=2.31.0`)

## Running the Script

```bash
# Basic generation
python3 generate_twine.py <model> <description_file> -o output.twee

# Skip initial generation; repair an existing output file
python3 generate_twine.py <model> <description_file> --continue -o output.twee

# More repair rounds (default: 3)
python3 generate_twine.py <model> <description_file> --max-fix-rounds 10

# Debug: print prompts and/or raw LLM responses to stdout
python3 generate_twine.py <model> <description_file> --print-prompt --print-response

# Optional: detect weak symmetries during analysis
python3 generate_twine.py <model> <description_file> --detect-weak-symmetries
```

All progress/report output goes to **stderr**; the `.twee` story is written to the output file.

## Core Concepts (from the paper)

### Why macros and variables were abandoned
LLMs consistently misspell variable names, forget to update them, produce broken conditionals, and cannot maintain symbolic consistency across long branching texts. Macros also couple textual generation with execution semantics, preventing post-hoc analysis.

### State-encoded passage names
All narrative state is encoded in passage names as hyphen-separated tokens:

```
LocationName[-Token1-Token2-...]
```

- `LocationName`: camelCase location descriptor, no hyphens, no underscores.
- `StateToken_i`: short Boolean flags encoding one fact about the world (e.g. `WithLyra`, `HasKeycard`, `JoinedFactionA`).
- **Absence = default/negative state.** No negation tokens like `NoKeycard` or `Alone` — the absence of `HasKeycard` already encodes "doesn't have keycard".

**Token conservation**: when passage S links to T, T must carry forward all persistent tokens from S unless the narrative explicitly changes them (meeting a character adds `MetX`; losing an item removes `HasItemX` and adds `LostItemX`).

### Symmetry vs. Asymmetry
For a target passage X with incoming sources S = {s₁, s₂, ...}, define the overlap:

```
O(s, X) = T̃(s) ∩ T̃(X)       where T̃ is the filtered token set
```

- **Symmetry**: all sources share the same overlap with X — valid reconvergence of compatible states. Not inherently bad; enables narrative economy. But *excessive* symmetry (branches merging too early) reduces player agency.
- **Asymmetry**: sources have *different* overlaps with X — incompatible states converging into one passage. Always flagged as a defect (e.g. one route has `WithLyra`, another doesn't, yet X describes Lyra as present).

Token filtering (`T̃`) removes neutral tokens (`Alone`, `Solo`, `EmptyInventory`, etc.) and synthetic negations (`No` + capital letter, `Without*`) before computing overlaps, because these cause spurious asymmetry detections.

### Trap cycles (bad SCCs)
A strongly connected component C is a trap if:
- at least one edge enters C from outside (player can enter), AND
- no edge leaves C to outside (player cannot escape).

This is stricter than just "any cycle" — backtracking loops with at least one exit are allowed.

### Dead-ends
Non-ending passages from which no `Ending-*` passage is reachable, detected by reverse-BFS from all endings.

## Architecture

Everything lives in `generate_twine.py` (~1230 lines). There are no modules or packages. The flow is:

1. **Prompt construction** — `build_prompt()` / `build_fix_prompt()` / `build_*_fix_prompt()` assemble the full LLM prompt, always prefixing `build_common_instructions()` which encodes the Twee authoring rules.

2. **LLM communication** — `request()` POSTs to `http://localhost:11434/api/generate` (Ollama REST API, non-streaming). All fix request helpers call this.

3. **Twee parsing** — `parse_passages_and_links()` extracts passage names and the link graph via regex. `extract_passage_spans()` returns byte-level spans for patch application.

4. **Graph analysis** — `analyze_twee()` orchestrates:
   - `find_cycles()` — Tarjan SCC to detect trap cycles (SCC with external incoming but no outgoing edges)
   - `compute_dead_ends()` — reverse-BFS from `Ending-*` passages to find unreachable non-endings
   - `detect_asymmetries()` — computes overlaps O(s,X) per source, flags targets where overlaps differ across sources
   - `detect_symmetries()` — informational only (not repaired), reports where branches legitimately converge

5. **Iterative repair loop** — fixed priority per round: **missing passages → cycles → dead-ends → asymmetries**. Only one issue class is fixed per round; the loop re-analyzes after each patch. Asymmetry counts may temporarily *increase* as fixes introduce new passages — this is expected and observed in experiments.

6. **Patch application** — `apply_structural_patch()` merges an LLM-produced patch into the full story: empty body = delete passage; non-empty body = replace or add. Preserves original passage order for existing passages; appends new ones.

7. **CSV logging** — `log_metrics()` appends one row per round to `log.csv` (columns: `round, passages, links, undefined, endings, cycles, dead, asymmetries`).

## Key Conventions

- **Endings**: passage names must start with `Ending-`, must have no outgoing links, and no `[` or `]` in the body. At least one good + at least three bad endings required.
- **Links**: only `[[Text->PassageName]]` format; one per line; descriptive text must appear before the first link in every passage.
- **No Twee scripting**: zero `<<set>>`, `<<if>>`, or any macros. All state lives in the graph structure.
- **Meta-passages** (`StoryTitle`, `StoryData`) are excluded from graph analysis.
- **StoryStart**: must exist and contain 8–12 lines of narrative introduction before any choices.

## Input/Output Files

| File | Purpose |
|---|---|
| `gamebook_description.txt` | Full story brief used in paper experiments ("Ashfall: Roads of Ruin") |
| `gamebook_description_medium.txt` / `gamebook_description_minimal.txt` | Shorter scenario variants |
| `output.twee` | Generated + repaired story; importable into [twinery.org](https://twinery.org) |
| `log.csv` | Round-by-round structural metrics for scientific analysis |
| `log_*.csv` / `output_*.twee` | Archived runs from paper experiments |
