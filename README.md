# Historical & Art-Historical Timeline Data Extraction Pipeline (1420–1550)

A modular, multi-provider pipeline for extracting historical events from academic PDF textbooks, with sliding-window context, automated Table of Contents (TOC) chapter tracking, fact-checking audits, entity deduplication (Union-Find), ISO 8601-2 EDTF date normalization, stratified evaluation sampling, and collision-free single-plot visualizations.

Developed as part of a Digital Humanities Data Analysis project.

> [!NOTE]
> **Project Scope & Focus:**
> While the codebase contains architectural schemas, system prompts, and classification logic for Art-Historical Extraction (`A_...pdf`), this module is currently an experimental work-in-progress (WIP). **The current operational focus, evaluation, and validated production pipeline are dedicated exclusively to Historical Events (`H_...pdf`).**

---

## Features

- **Multi-Provider LLM Support**: Native Google Gemini support, OpenAI (`gpt-4o`, `gpt-4o-mini`), Anthropic Claude, DeepSeek, Groq, Mistral, and local offline models via **Ollama / vLLM / LM Studio**.
- **Historical Event Extraction (Primary Focus)**: Captures political, military, legal, religious, diplomatic, and institutional milestones (1420–1550) with 100% pure source evidence.
- **Robust Caching & Resilience**:
  - Two-stage SHA-256 caching preventing redundant API calls.
  - Automatic JSON truncation repair (`repair_truncated_json`) rescuing cut-off responses.
  - Exponential backoff with rate-limit and server-overload safeguards.
- **Entity Consolidation**:
  - Graph-based clustering (Union-Find) with title similarity, category compatibility, and LLM-based pairwise disambiguation.
- **Bilingual Date Normalization (DE & EN)**:
  - Supports German and English century forms (`15. Jh.`, `15th century`, `XVth c.`), decades (`1430er`, `1430s`), fuzzy qualifiers (`um/about`, `ca.`, `Mitte/mid`), and exact dates formatted according to **ISO 8601-2 EDTF**.
- **Stratified Evaluation Sampling**:
  - Generates reproducible, epoch-stratified random samples (default 25%) across extracted datasets (`medieval`, `transitional`, `early_modern`, `unclear`) with ready-to-use human evaluation columns (`eval_event_is_valid`, `eval_dating_accurate`, `eval_epoch_accurate`, etc.).
- **Consolidated Timeline & Epoch Visualization**:
  - High-resolution (300 DPI) single-plot architecture with collision-free interval track allocation.
  - Calculates historiographical transition boundaries using two complementary DH methodologies:
    - **Method A**: Core Transition Interquartile Range (IQR Q25–Q75 Boxplot within empirical epoch coexistence).
    - **Method B**: Gaussian-Weighted Shannon Entropy Curve $H(t)$ (contiguous high-ambiguity transition zones where $H \ge 70\%$ of peak).

---

## Directory Structure

```text
├── sources/                   # PDF textbooks (copyright-restricted, not tracked in git)
├── output/                    # Normalized CSV timelines and extraction caches
│   └── eval/                  # Stratified 25% evaluation sample CSVs and JSONs
├── plots/                     # High-resolution (300 DPI) generated visualization plots
├── schemas.py                 # Pydantic structured output models
├── prompts.py                 # Historical & art-historical system instructions
├── ocr_utils.py               # OCR text cleaning and date artifact repairs
├── llm_extractor.py           # Universal LLM client, caching & page extraction
├── consolidation.py           # Entity deduplication & graph clustering
├── date_normalizer.py         # Historical date normalization (ISO 8601-2 EDTF)
├── evaluation_sampler.py      # Stratified 25% evaluation sampling tool
├── visualization.py           # Consolidated timeline & epoch visualisation tool (single-plot)
├── run_pipeline.py            # Main pipeline orchestrator
├── requirements.txt           # Project dependencies
├── pyproject.toml             # Project package configuration
└── .env.example               # Environment configuration template
```

---

## Quickstart

### 1. Installation
Clone this repository and install the dependencies:

```bash
git clone https://github.com/your-username/timeline-data-extraction.git
cd timeline-data-extraction
pip install -r requirements.txt
```

### 2. Configuration
Copy `.env.example` to `.env` and provide your API key or local model configuration:

```bash
cp .env.example .env
```

Edit `.env`:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
LLM_MODEL=gemini-3.5-flash-lite
```

*(For running with local Ollama: set `LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=llama3.1`).*

### 3. Run Extraction
Place your PDF files into `sources/` and run:

```bash
python run_pipeline.py
```

The extracted timeline datasets will be saved as normalized CSV files in `output/`.

### 4. Run Evaluation Sampling
To draw an epoch-stratified 25% random sample with empty human evaluation annotation columns for manual verification:

```bash
python evaluation_sampler.py --fraction 0.25 --seed 42
```

The sample files and master evaluation table are exported to `output/eval/`.

### 5. Generate Visualizations
To generate publication-ready timeline charts and statistical epoch transition plots:

```bash
python visualization.py --dir output --plots-dir plots --dpi 300
```

The resulting PNG plots will be saved to `plots/`.

---

## Command Line Interface (CLI Arguments)

Each executable module provides a built-in `--help` interface and can be parameterized via command-line arguments:

### 1. `run_pipeline.py` (Main Pipeline Orchestrator)
Orchestrates PDF ingestion, TOC parsing, page extraction, entity consolidation, and date normalization.

```bash
python run_pipeline.py [OPTIONS]
```

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--auto` / `--no-interactive` | flag | `.env` setting | Disables interactive terminal prompts for ambiguous candidate merges; delegates resolution to the LLM. |
| `--interactive` | flag | `.env` setting | Prompts the user in the terminal `[y/n]` for ambiguous candidate pairs. |
| `--overwrite` | flag | `False` | Overwrites existing CSV files in `output/` (by default, existing book outputs are skipped). |

### 2. `date_normalizer.py` (Historical Fuzzy Dating Codebook)
Normalizes historical dates, fuzzy intervals, centuries, and spans into ISO 8601-2 EDTF format offline without API costs.

```bash
python date_normalizer.py [OPTIONS]
```

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dir` | path | `output/` | Directory containing CSV files to normalize. |
| `--file` | path | `None` | Path to a single specific CSV file to normalize. |
| `--no-split` | flag | `False` | Keeps undated events in the main CSV instead of splitting them into a separate `_undated.csv`. |

### 3. `evaluation_sampler.py` (Stratified Evaluation Sampling)
Draws reproducible, epoch-stratified random samples across extracted timeline datasets for human annotation and verification.

```bash
python evaluation_sampler.py [OPTIONS]
```

| Argument | Shortcut | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input-dir` | `-i` | `output/` | Directory containing source timeline CSV files. |
| `--output-dir` | `-o` | `output/eval/` | Destination directory for evaluation sample CSVs. |
| `--fraction` | `-f` | `0.25` (25%) | Sampling fraction per source dataset. |
| `--seed` | `-s` | `42` | Random seed for exact reproducibility. |
| `--no-stratified` | | `False` | Disables stratification by `epoch_classification` (pure random sampling). |
| `--include-undated`| | `False` | Includes undated records (`*_undated.csv`) in the sampling pool. |
| `--no-eval-cols` | | `False` | Omits the empty human evaluation annotation columns (`eval_dating_accurate`, `eval_epoch_accurate`, etc.). |

### 4. `visualization.py` (Consolidated Timeline & Epoch Visualisation Tool)
Generates single-plot collision-free timelines and comparative cross-source charts using 2 statistical transition era methodologies (Method A: Core IQR Boxplot, Method B: Shannon Entropy Window).

```bash
python visualization.py [OPTIONS]
```

| Argument | Shortcut | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dir` | `-d` | `output/` | Directory containing event CSV files to visualize. |
| `--plots-dir` | `-o` | `plots/` | Directory where generated high-resolution PNG plots are saved. |
| `--year-min` | | `1420` | Lower calendar year boundary for plotted events. |
| `--year-max` | | `1550` | Upper calendar year boundary for plotted events. |
| `--dpi` | | `300` | Resolution (DPI) for generated plot graphics. |

### 5. `consolidation.py` (Offline Decision Enrichment)
Auxiliary tool to re-link or enrich saved deduplication decisions with metadata and event text evidence.

```bash
python consolidation.py [OPTIONS]
```

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--enrich` | flag | `False` | Algorithmically enriches `consolidation_decisions.json` with event IDs and text evidence. |
| `--file` | path | `output/consolidation_decisions.json` | Path to the decisions JSON file. |
| `--dir` | path | `output/` | Path to the directory containing timeline CSVs. |

---

## Historical Fuzzy Dating Codebook & Visual Representation

### Open-Ended Boundaries (`RULE_POST_QUEM` / `RULE_ANTE_QUEM`) & Arbitrary 10-Year Visualization Cap

- In `date_normalizer.py`, `edtf_code` preserves strict **ISO 8601-2 EDTF** open-ended semantics:
  - *Terminus post quem* (e.g., `seit 1502`, `nach 1480`) $\rightarrow$ `YYYY/..` (e.g., `1502/..`).
  - *Terminus ante quem* (e.g., `vor 1450`, `spätestens 1510`) $\rightarrow$ `../YYYY` (e.g., `../1450`).
- Because an open-ended interval has no closed numerical end for timeline plotting, `fuzzy_latest` (for *post quem*) and `fuzzy_earliest` (for *ante quem*) apply an **arbitrary 10-year visualization cap** (`OPEN_BOUND_VISUALIZATION_CAP_YEARS = 10`, clamped to `[1420, 1550]`).
- **Analytical distinction:** This 10-year cap exists **strictly for visual rendering** and does not represent a real historical duration. Accordingly, `fuzzy_anchor_year` stores the documented boundary year, while `fuzzy_delta` is `None` (no symmetric $\pm$ uncertainty), and statistical transition calculations (Method A IQR & Method B Entropy) continue to rely on `year_start` / `year_end`.

### Timeline Visual Grammar (`visualization.py`)

| Date Category | Visual Representation | Meaning |
| :--- | :--- | :--- |
| **Single-Year Exact Event** | `●` | Single dot at `year_start`. |
| **Exact Multi-Year Span** | `●━━━●` | Solid bar from `year_start` to `year_end` with dots at **both** ends. |
| **Approximate Anchored Date** (`um 1460`, `about 1500`, `fuzzy_anchor_year` set) | `───●───` | Prominent dot at `fuzzy_anchor_year` with **open** uncertainty wings extending left (`fuzzy_earliest`) and right (`fuzzy_latest`) and **no dots** at the outer ends. |
| **Post Quem** (`RULE_POST_QUEM`, `YYYY/..`) | `●───` | Dot **only** on the known lower boundary (`fuzzy_anchor_year`); open-ended strip extending right up to the arbitrary 10-year visualization cap with **no dot** on the open end. |
| **Ante Quem** (`RULE_ANTE_QUEM`, `../YYYY`) | `───●` | Dot **only** on the known upper boundary (`fuzzy_anchor_year`); open-ended strip extending left down to the arbitrary 10-year visualization cap with **no dot** on the open end. |
| **Unanchored Fuzzy Span** (e.g. century fraction, `1499~/1500~`) | `───────` | Open uncertainty bar from `fuzzy_earliest` to `fuzzy_latest` with **no dots** on either end. |
