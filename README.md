<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" />
  <img src="https://img.shields.io/badge/Ollama-required-orange.svg" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" />
  <img src="https://img.shields.io/badge/Twine/Twee-supported-purple.svg" />
  <img src="https://img.shields.io/badge/Status-Research%20Project-informational.svg" />
</p>

# Symmetry-Aware LLM-Driven Generation and Repair of Twine/Twee Interactive Fiction Graphs

This repository contains a research-oriented framework for **automated generation, structural analysis, and iterative repair** of interactive fiction (IF) graphs using **Large Language Models (LLMs)**.  
The system produces complete branching narratives in the **Twine/Twee** format and fixes structural inconsistencies through a hybrid method combining LLM rewriting with graph-theoretic validation.

---

## Citation

If you use this repository, algorithms, prompts, analysis tools, or experimental results in academic work, please cite:

### BibTeX

```bibtex
@Article{sym18010113,
  AUTHOR = {Puchalski, Marcin and Woźna-Szcześniak, Bożena},
  TITLE = {Symmetry-Aware LLM-Driven Generation and Repair of Interactive Fiction Graphs in Twine/Twee},
  JOURNAL = {Symmetry},
  VOLUME = {18},
  NUMBER = {1},
  YEAR = {2026},
  ARTICLE-NUMBER = {113},
  DOI = {10.3390/sym18010113},
  URL = {https://www.mdpi.com/2073-8994/18/1/113}
}
```

### APA (MDPI style)

Puchalski, M., & Woźna-Szcześniak, B. (2026).  
*Symmetry-aware LLM-driven generation and repair of interactive fiction graphs in Twine/Twee*.  
**Symmetry, 18**(1), Article 113. https://doi.org/10.3390/sym18010113

---

## Authors and Affiliation

**Marcin Puchalski**  
**Bożena Woźna-Szcześniak**  
Faculty of Science and Technology  
Jan Dlugosz University in Czestochowa  
Czestochowa, Poland

---

## Project Overview

This project implements:

- **LLM-based generation** of full Twine/Twee stories with state encoded in passage names as `@token` flags — no scripting variables.
- **Automatic narrative-graph analysis**, detecting:
  - missing passages (broken links),
  - trap cycles (SCCs with no exit),
  - non-ending dead-end states,
  - naming-based state asymmetries (cross-branch inconsistencies),
  - optional symmetry analysis.
- **Iterative repair loop** with fixed priority: missing passages → cycles → dead-ends → asymmetries. Repairs are applied one class per round until the graph is structurally sound.
- **Self-generated token vocabulary** (`StoryVocabulary` passage): the LLM defines its own state tokens at generation time; they are injected into all subsequent repair prompts.
- **CSV structural logging** for scientific analysis of the convergence process.
- **Import-ready `.twee` output**, compatible with the Twine editor.
- **Narrative consistency checking** via `walk_narrative.py`: DFS walk of every link with a rolling LLM-maintained story summary, flagging continuity errors.

---

## Requirements

### 1. Python
Python **3.9+** recommended.

### 2. Ollama
Install and run from:  
https://ollama.com

Start the Ollama server:

```bash
ollama serve
```

### 3. At Least One Installed Model

Example:

```bash
ollama pull deepseek-v3.1:671b-cloud
```

---

## Installation

```bash
git clone https://github.com/nosferathoo/generate_twine
cd generate_twine
pip install -r requirements.txt
```

Ensure Ollama is running:

```bash
ollama serve
```

---

## Usage — Story Generation (`generate_twine.py`)

### Basic generation

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt -o output.twee
```

### Split description files *(experimental)*

> **Warning:** `--world-facts` and `--story-arc` are experimental. Splitting the description into separate files can cause the LLM to treat them as independent sources and introduce cross-file inconsistencies (characters or events referenced in one file that are not established in the other). Use the combined `gamebook_description.txt` for more reliable results.

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt \
  --world-facts world_facts.txt --story-arc story_arc.txt -o output.twee
```

### Continue mode (skip initial generation, repair only)

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --continue
```

### Increase repair rounds

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --max-fix-rounds 20
```

### Verbose per-round logging

Saves each round's prompt, LLM response, current story state, and structural report to a `logs/` folder:

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --verbose-logs
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --verbose-logs --logs-dir my_logs/
```

### Show symmetry analysis

Symmetry reporting is hidden by default. Enable with:

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --show-symmetries
```

### Debug — print prompts and/or raw LLM responses

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --print-prompt --print-response
```

### Detect weak symmetries

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --detect-weak-symmetries
```

---

## Usage — Narrative Consistency Checking (`walk_narrative.py`)

`walk_narrative.py` performs a DFS walk of every link in a generated story, checking each step for narrative consistency using a local LLM.

The LLM maintains a **rolling one-paragraph summary** of the story so far. At each step it receives: the current summary, the current passage, the chosen link, and the next passage. It responds with `OK` or `ISSUE: <description>` and updates the summary.

### Basic usage

```bash
python3 walk_narrative.py deepseek-v3.1:671b-cloud output.twee
```

### Collect all issues (instead of stopping at the first)

```bash
python3 walk_narrative.py deepseek-v3.1:671b-cloud output.twee --collect-all
```

### Specify output report file

```bash
python3 walk_narrative.py deepseek-v3.1:671b-cloud output.twee --output report.txt
```

### Debug — print prompts and/or responses

```bash
python3 walk_narrative.py deepseek-v3.1:671b-cloud output.twee --print-prompt --print-response
```

---

## Description Files

| File | Purpose |
|---|---|
| `gamebook_description.txt` | Full 5-act story brief used in paper experiments ("Ashfall: Roads of Ruin") |
| `gamebook_description_3act.txt` | Simplified 3-act variant (2 fragments, 2 factions, 3 characters) — converges reliably |
| `gamebook_description_medium.txt` | Medium-length scenario variant |
| `gamebook_description_minimal.txt` | Minimal scenario for quick tests |
| `world_facts.txt` | World overview, characters, factions — for use with `--world-facts` |
| `story_arc.txt` | Act-by-act structure with branch points — for use with `--story-arc` |

---

## Output Files

### `output.twee`
Final story in valid Twee format. Can be imported and tested at https://twinery.org

### `log.csv`
Round-by-round structural metrics: passages, links, missing passages, endings, cycles, dead-ends, asymmetries.

### `logs/` (with `--verbose-logs`)
Per-round files: `roundNNN_prompt.txt`, `roundNNN_response.txt`, `roundNNN_current.twee`, `roundNNN_log.txt`.

### `narrative_issues.txt`
Report produced by `walk_narrative.py` listing each detected consistency issue with its full route.

---

## License

...

---

## Acknowledgements

This research was conducted at the  
Faculty of Science and Technology,  
Jan Dlugosz University in Czestochowa.
