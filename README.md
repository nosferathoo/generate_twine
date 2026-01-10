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

A full scientific publication describing this method will be released soon.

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

- **LLM-based generation** of full Twine/Twee stories.
- **Automatic narrative-graph analysis**, detecting:
  - missing passages,
  - trap cycles (cycles without exits),
  - non-ending dead-end states,
  - naming-based state asymmetries,
  - optional symmetry analysis.
- **Iterative repair loop**, where:
  - the LLM generates missing passages,
  - or produces minimal structural patches fixing cycles, dead-ends, or asymmetry,
  - until the narrative becomes structurally sound.
- **CSV structural logging**, enabling scientific analysis of the convergence process.
- **Import-ready `.twee` output**, compatible with the Twine editor.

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

## Usage Examples
### Basic story generation

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt -o output.twee
```

### Continue mode (skip initial generation)

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --continue
```

### Increase number of repair rounds

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --max-fix-rounds 10
```

### Debug mode — print the prompt

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --print-prompt
```

Prints the generated prompt(s) to stdout (useful for logging or prompt audits). The script still continues with generation/repair unless you stop it.

### Debug mode — print raw LLM responses

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --print-response
```

Prints the raw response returned by Ollama for the initial generation and any subsequent fix requests, while still writing the resulting `.twee` file(s).

### Optional analysis — detect weak symmetries

```bash
python3 generate_twine.py deepseek-v3.1:671b-cloud gamebook_description.txt --detect-weak-symmetries
```

Enables additional asymmetry checks that flag targets whose incoming sources all share at least one state token that the target name does not include (excluding `Ending-` passages).

---

## Help / Command-Line Arguments

Show help:

```bash
python3 generate_twine.py --help
```

or:

```bash
python3 generate_twine.py -h
```

---

## Output Files

### `output.twee`
Final story in valid Twee format.  
Can be imported and tested using:  
https://twinery.org  

### `log.csv`
A round-by-round structural report including counts of:
- passages  
- links  
- missing passages  
- endings  
- cycles  
- dead-end passages  
- asymmetries  

---

## License

...

---

## Acknowledgements

This research was conducted at the  
Faculty of Science and Technology,  
Jan Dlugosz University in Czestochowa.

