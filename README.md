# Lipidomics Data Analysis Platform

An interactive, high-throughput web application built with **Shiny for Python**, designed for automated ingestion, preprocessing, multivariate statistics, structural distribution profiling, and AI-assisted scientific reporting of mass-spectrometry lipidomics and metabolomics data.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Capabilities & Highlights](#key-capabilities--highlights)
3. [System Architecture & File Organization](#system-architecture--file-organization)
4. [Data Model & Pipeline Contracts](#data-model--pipeline-contracts)
5. [Comprehensive Feature & Tab Walkthrough](#comprehensive-feature--tab-walkthrough)
   - [1. Upload Data & Cohort Mapping](#1-upload-data--cohort-mapping)
   - [2. PCA & Dimensionality Reduction](#2-pca--dimensionality-reduction)
   - [3. Chain Length Distribution](#3-chain-length-distribution)
   - [4. Unsaturation Profiling](#4-unsaturation-profiling)
   - [5. Head Group Dynamics](#5-head-group-dynamics)
   - [6. Lipid Class Overview](#6-lipid-class-overview)
   - [7. Statistics & Hypothesis Testing](#7-statistics--hypothesis-testing)
   - [8. Lipid Explorer](#8-lipid-explorer)
   - [9. Sub-groups (Storage Lipids & Sphingolipids)](#9-sub-groups-storage-lipids--sphingolipids)
   - [10. Insights](#10-insights)
   - [11. AI Scientific Report Generator](#11-ai-scientific-report-generator)
6. [Interactive Toolbar, Modal Enlarge & Bulk Export](#interactive-toolbar-modal-enlarge--bulk-export)
7. [Input Data Specifications](#input-data-specifications)
8. [Installation & Setup](#installation--setup)
9. [Running the Application](#running-the-application)
10. [Testing Suite](#testing-suite)
11. [Security & Deployment Hardening](#security--deployment-hardening)
12. [Developer & AI Context Guide (Architecture & Pitfalls)](#developer--ai-context-guide-architecture--pitfalls)

---

## Project Overview

In lipidomics mass spectrometry (MS), datasets often encompass hundreds or thousands of lipid species across multiple experimental cohorts, biological replicates, and technical runs. Raw exports from software such as MS-DIAL, LipidSearch, or Lipotype contain heterogeneous shorthand annotations (e.g., adducts, plasmalogens, semicolon isomer notations), non-lipid contaminants, and unstandardized header structures.

This platform automates the entire end-to-end analytical workflow:
- **Cleans and standardizes raw exports** by stripping non-lipid contaminants (vitamins, chemical siloxanes, plasticizers) and extracting structural metadata (acyl chain lengths, double-bond unsaturation, head groups).
- **Infers cohort replicate structures** automatically while allowing interactive manual curation and confirmation.
- **Performs statistical modeling**, including PCA, ANOVA, post-hoc tests with multiple-testing corrections (FDR, Bonferroni, Holm-Sidak), Gaussian curve fitting, and volcano plots.
- **Renders publication-ready, colorblind-safe visualizations** (heatmaps, KDE distributions, dendrograms, 3D PCA, confidence ellipses, box/strip plots) using Okabe-Ito, Viridis/PuBu, and diverging blue-to-orange palettes (zero red/green pairings) with vector/raster export (EPS default, PNG 300/600 DPI, PDF, SVG) and bulk ZIP archiving.
- **Synthesizes multi-page scientific reports** via OpenAI GPT-4o, converting analytical and statistical results into tailored narratives for researchers, clinicians, or lay audiences.

---

## Key Capabilities & Highlights

- **Robust Ingestion Engine**: Automatic identification of abundance columns vs. metadata columns; parsing of IUPAC, shorthand, and adduct-annotated lipid strings.
- **Interactive Cohort Assignment**: Real-time editable cohort table with heuristic confidence scoring (Clear, Ambiguous, Singleton) and reactive execution gating.
- **Multivariate Profiling**: 2D and 3D PCA projections, scree plots, PC loading bar charts for biomarker discovery, and 95% confidence replicate ellipses.
- **Quality Control (QC)**: Replicate-level Pearson correlation matrix with block-clustering by cohort, gated by a manual execution trigger to ensure UI responsiveness.
- **Single-Lipid Resolution**: Dedicated Lipid Explorer featuring combined box-and-strip plots displaying raw replicate abundances grouped by cohort.
- **Colorblind-Friendly Visual Design**: All categorical plots use an Okabe-Ito-inspired palette, continuous heatmaps use sequential `PuBu` / `viridis`, and diverging Z-score/correlation/fold-change heatmaps use a Blue–White–Orange (`cb_div_blue_orange`) scale with zero red/green color schemes.
- **Missing-Data Inspection & Handling**: Dedicated Upload-tab diagnostics table (`Columns with Missing / Zero Data`) paired with configurable handling (`smart_b` Group-Aware Filter + Half-Minimum Imputation, `option_a` Ignore NaN, or `legacy_zero`) and an optional *"Also treat 0 values as missing"* toggle.
- **Modular Export Engine**: Every figure can be enlarged in a modal dialog or downloaded individually as EPS (default), PNG (300 or 600 DPI), PDF, or SVG. Every analytical tab contains a 1-click **Download All (ZIP)** button backed by an async export lock to avoid race conditions.
- **Production Security Hardening**: HTTP security headers (`SecurityHeadersMiddleware`), XSS neutralization on Markdown rendering, CSV formula injection protection, validated uploads, per-session AI rate limiting, and opt-in server-side API key usage (`ALLOW_SERVER_API_KEY`).
- **AI Synthesis**: Direct streaming generation of formal bioinformatics reports via GPT-4o using structured, hallucination-resistant JSON statistical payloads.

---

## System Architecture & File Organization

```
lipids-final/
├── app/
│   ├── app.py              # Main Shiny application (UI, server reactives, plot registries, security middleware, downloads)
│   ├── analysis.py         # Statistical calculations, aggregations, colorblind-safe publication plots
│   ├── preprocessing.py    # Raw data ingestion, column inference, missing-data detection/imputation, lipid parsing
│   ├── report_context.py   # Statistical serialization engine for AI report JSON payloads
│   ├── llm_service.py      # OpenAI AsyncOpenAI client, prompt-injection guards & streaming generation
│   └── __init__.py
├── tests/
│   ├── test_analysis.py     # Unit and integration tests for analysis.py
│   ├── test_preprocessing.py# Tests for lipid string parsing and robust ingestion
│   ├── test_plot_returns.py # Tests ensuring all plots return valid matplotlib figures (CSV + synthetic Excel)
│   └── test_security.py     # Regression tests for headers/HSTS, XSS, CSV formula injection, uploads & LLM guards
├── .env.example            # Template for optional OPENAI_API_KEY, ALLOW_SERVER_API_KEY, HOST, and PORT
├── .gitignore              # Ignores virtualenvs, caches, local .env files, and runtime app/www/reports/ outputs
├── HOW_IT_WORKS.md         # Non-technical, step-by-step walkthrough of every tab and calculation
├── example_data.csv        # Minimal working dataset for testing
├── example_header.csv      # Minimal custom header mapping file
├── requirements.txt        # Python dependency declarations
├── run.py                  # CLI launcher script reading HOST and PORT env vars (defaults: 127.0.0.1:8000)
└── README.md               # Complete project documentation
```

---

## Data Model & Pipeline Contracts

The application maintains a strict, reactive data contract across modules:

| DataFrame Contract | Description | Schema / Shape |
| :--- | :--- | :--- |
| `df_raw` | Filtered, deduplicated raw abundance matrix. | Columns: `["Sample Name", Exp1, Exp2, ...]` |
| `df_meta` | Extracted structural metadata parsed from lipid names. | Columns: `["Sample Name", "Head Group", "Head Group 2", "Acyl Chain Length", "Unsaturation", "Unsaturation 2"]` |
| `df_exps` | Experiment-to-Cohort mapping metadata. | Columns: `["Exp", "Mutation", "Replicate"]` (`Mutation` = Cohort name) |
| `df_p` | Replicate-level abundance data where columns are renamed to cohort names. | Columns: `["Sample Name", CohortA, CohortA, CohortB, ...]` (duplicate names represent technical/biological replicates) |
| `df_cohort` | Aggregated abundance per cohort (mean, median, or sum). | Index: `Sample Name`, Columns: Unique Cohort names |
| `df_pca` | PCA projection coordinates per cohort. | Index: Cohort names, Columns: `["PC1", "PC2", "PC3"]` |

---

## Comprehensive Feature & Tab Walkthrough

### 1. Upload Data & Cohort Mapping
- **File Input**: Supports multi-file upload of `.csv`, `.xls`, and `.xlsx` files with automated sheet detection.
- **Robust Preprocessing Toggle**: Strips known metadata columns (`Average Rt(min)`, `Adduct type`, `Formula`, `SMILES`, `Total score`, etc.) and filters non-lipid contaminants (siloxanes, phthalates, vitamins, cofactors).
- **Cohort Mapping Table**: Interactive, editable table allowing users to rename cohorts, reassign samples, or exclude specific outliers (`Include = False`).
- **Confidence Scoring**: Displays a live badge indicating naming certainty:
  - 🟢 **Clear replicate naming detected** ($\ge 80\%$ confidence)
  - 🟡 **Ambiguous sample naming** ($40\% - 79\%$ confidence)
  - 🔴 **No clear replicates detected** ($< 40\%$ confidence)
- **Missing Value Handling & Diagnostics**:
  - **Missing value strategy** (`missing_mode`): choose **Smart Group-Aware Filter + Half-Minimum Imputation (`smart_b`, default)**, **Ignore Missing (NaN) in Averages & Stats (`option_a`)**, or **Replace with 0 (`legacy_zero`)**.
  - **Zero-as-Missing Toggle** (`treat_zero_as_missing`, unchecked by default): optionally treats explicit `0` intensities as missing values during imputation/filtering.
  - **Columns with Missing / Zero Data**: live diagnostic table listing per-column `NaN` and `0` counts right on the Upload tab.
- **Cohort Confirmation**: Clicking **"Confirm Cohort Mapping"** locks assignments and unblocks all downstream analytical tabs via the reactive signal `_cohort_confirmed`.

### 2. PCA & Dimensionality Reduction
- **Explained Variance**: Bar chart showing percentage of variance explained by each principal component.
- **2D Scores Plot**: Scatter plot of cohort centroids along PC1 vs. PC2.
- **3D Scores Plot**: Interactive 3D projection (PC1, PC2, PC3) for resolving higher-order clusters.
- **Replicate Scatter with 95% Confidence Ellipses**: Individual replicate data points mapped with 95% bivariate normal confidence ellipses for each cohort. Replicates are annotated with their original sample names.
- **Scree Plot**: Visual inflection point test (Elbow method) showing cumulative and individual variance.
- **Top Lipid Loadings**: Horizontal bar charts displaying the top positive and negative contributing lipid species for PC1, PC2, and PC3.
- **Cohort Clustering Dendrogram**: Hierarchical agglomerative clustering dendrogram based on full lipidomic profiles.
- **Replicate Correlation Matrix (QC)**: High-resolution Pearson correlation heatmap between all individual replicates, with colored bounding boxes grouping same-cohort replicates. Includes a dedicated **"Run QC"** button to prevent UI blocking on large datasets.
- **Data Downloads**: Download PCA scores and explained variance tables as CSV.

### 3. Chain Length Distribution
- **KDE / Histogram**: Kernel density estimation comparing total acyl carbon distributions across cohorts.
- **Z-score & Correlation Heatmaps**: Standardized cross-cohort comparisons and chain length correlation structures.
- **Proportions & Fold Change Heatmaps**: Relative proportions and log2 fold-changes against a user-selected control cohort.
- **Gaussian Fit**: Parametric modeling of chain length distributions to detect bimodality or skewness.
- **Odd-Chain Analysis**: Bar chart and KDE quantification of odd-chain fatty acids (e.g., C15, C17, C31, C33, C35), often indicating microbial, dietary, or specific $\alpha$-oxidation shifts.
- **Threshold Head Group Breakdowns**: Subsets highlighting headgroup distributions for very long chains ($\ge 50$ carbons), medium chains ($\le 30$ carbons), and short chains ($\le 20$ carbons).

### 4. Unsaturation Profiling
- **KDE Distribution**: Profile of total double bonds (0 to 12+) across cohorts.
- **Heatmaps**: Proportions, Z-scores, inter-unsaturation correlation, and log2 fold change relative to control.
- **Saturation Bins**: Detailed breakdown into:
  - **Saturated (0 db)**: Fatty acids with no double bonds.
  - **Monounsaturated (1 db)**: Mono-olefins.
  - **Polyunsaturated (2+ db)**: PUFAs prone to lipid peroxidation.

### 5. Head Group Dynamics
- **Donut Chart**: High-level composition of dominant lipid head groups (PC, PE, PI, PS, SM, TG, DG, etc.).
- **Comparative Heatmaps**: Z-score profiles, correlation matrices, and log2 fold changes vs. control.
- **Head Group Abundance Bar Chart**: Interactive selector to inspect the absolute abundance of any individual head group across cohorts.

### 6. Lipid Class Overview
- **Compositional Pie Chart**: Overall lipid class distribution across the sample cohort.
- **Class Heatmaps**: Normalized proportions, Z-score signatures, and fold changes vs. control.

### 7. Statistics & Hypothesis Testing
- **Parameter Controls**: Select grouping variable (`Head Group 2`, `Acyl Chain Length`, `Unsaturation`), significance threshold ($\alpha$, default 0.05), and multiple-testing correction method:
  - **Benjamini–Hochberg (FDR)**
  - **Bonferroni**
  - **Holm–Sidak**
- **One-Way ANOVA**: Global hypothesis test per lipid bin (`tbl_anova` + CSV download).
- **Pairwise Post-Hoc**: Multi-comparison testing with corrected p-values (`tbl_posthoc` + CSV download).
- **Per-Bin t-Test vs. Control**: Targeted two-sample Welch t-tests against the chosen control cohort (`tbl_pw_stat` + CSV download).
- **Volcano Plot**: Scatter plot plotting $\log_2(\text{Fold Change})$ vs. $-\log_{10}(\text{adjusted } p\text{-value})$. Statistically significant bins are highlighted in their cohort color from the colorblind-safe Okabe-Ito palette (`#0072B2`, `#E69F00`, etc.), non-significant points in neutral grey (`#cccccc`), and the significance threshold line in purple (`#6A3D9A`).

### 8. Lipid Explorer
- **Individual Lipid Lookup**: Searchable dropdown allowing instant selection of any lipid in the dataset.
- **Box & Jittered Strip Plot**: Renders individual replicate data points over boxplots across all cohorts, allowing immediate verification of candidate biomarkers and detection of replicate outliers.

### 9. Sub-groups (Storage Lipids & Sphingolipids)
- **Storage Lipids (MADAG)**: Dedicated analysis of neutral/storage lipids (Monoacylglycerols, Diacylglycerols, Triacylglycerols) including proportions, fold change, and Z-score heatmaps.
- **Sphingolipids**: Specialized analysis of Ceramide, Sphingomyelin, and Hexosylceramide pathways.

### 10. Insights
- **Global Changes**: Automatic detection of lipids uniformly up-regulated or down-regulated across all experimental cohorts relative to control.
- **Cohort-Specific Biomarkers**: Identification of outlier lipids uniquely shifted in a single cohort.
- **CSV Downloads**: Exportable summary tables of global and specific changes.

### 11. AI Scientific Report Generator
- **Audience Adaptation**: Selectable report tone and complexity:
  - **Researcher**: Formal scientific manuscript format with precise nomenclature, log2FC, PCA variance, and FDR-corrected statistics.
  - **Clinician**: Actionable biomarker summary focusing on directional shifts and clinical relevance.
  - **Layperson**: Accessible explanation using biological analogies, avoiding heavy statistical jargon.
- **OpenAI GPT-4o Integration**: Uses `AsyncOpenAI` streaming to generate structured reports in real time.
- **Strict Hallucination Guards**: The LLM is supplied with an objective, pre-computed JSON payload (`report_context.py`) containing exact numbers, PCA distances, and statistical bounds, strictly forbidding external hallucinations.
- **Export Options**: Download generated reports as Markdown (`.md`) or Plain Text (`.txt`).

---

## Interactive Toolbar, Modal Enlarge & Bulk Export

### Per-Plot Toolbar
Every figure card includes a standardized bottom toolbar:
- **🔍 Enlarge**: Opens the plot in a high-resolution modal dialog with interactive zoom scaling (`100%`–`800%`).
- **⬇ Download**: Instant export in **EPS (default)**, **PNG (300 DPI)**, **PNG (600 DPI)**, **PDF**, or **SVG** format.

### Bulk Export Engine
Each analytical tab includes a format selector (`EPS` default, `PNG 300/600 DPI`, `PDF`, `SVG`) and a **"Download All (ZIP)"** button at the top right:
- Gathers all available figures on the active tab sequentially under an async export lock (`_plot_export_lock`) so concurrent downloads never interleave or corrupt Matplotlib buffers.
- Skips gated or uncomputed plots with explanatory notes in `SKIPPED_PLOTS.txt`.
- Compresses all outputs into a single archive (e.g., `lipidomics_pca_plots.zip`, `lipidomics_cl_plots.zip`).

---

## Input Data Specifications

The application accepts mass-spectrometry abundance matrices in CSV or Excel format.

### Format Option A: Single File (Auto-Inference)
A standard matrix where row 1 contains sample names and subsequent rows contain lipid species:
```csv
Sample Name,WT_Rep1,WT_Rep2,WT_Rep3,Mutant_Rep1,Mutant_Rep2,Mutant_Rep3
PC 34:1,102.4,98.6,105.1,45.2,42.8,44.1
PE 36:2,210.5,215.0,208.2,180.4,175.6,182.0
SM d18:1/16:0,55.3,58.1,54.9,92.4,88.7,90.2
TG 52:3,450.1,430.8,460.2,210.3,205.1,215.4
```

### Format Option B: Data File + Custom Header File
If your sample column names do not follow standard replicate conventions, upload a separate **Header CSV**:
```csv
Sample1,Sample2,Sample3,Sample4,Sample5,Sample6
Control,Control,Control,Treated,Treated,Treated
```
Set the cohort row index (e.g., row 2) in the Upload sidebar, and the application will map sample columns to cohorts automatically.

### Supported Lipid Nomenclature
The ingestion engine parses complex lipid naming conventions:
- Standard shorthand: `PC 34:1`, `PE 38:4`, `PI 38:4`, `PS 36:1`
- Sphingolipids & Ceramides: `Cer d18:1/24:0`, `SM d18:1/16:0`, `HexCer d18:1/24:1`
- Storage lipids: `TG 54:3`, `DG 36:2`, `MG 18:1`
- Ether / Plasmalogen lipids: `PC O-34:1`, `PE P-36:2`
- Adduct strings: `PC 34:1+HCOO`, `PE 36:2+H`, `TG 52:3+NH4`
- Multi-acyl / Semicolon strings: `PC 16:0_18:1`, `PE 18:0/20:4`

---

## Installation & Setup

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/hn1902/lipids-final.git
cd lipids-final
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional)
Copy [`.env.example`](.env.example) to `.env` (or `app/.env`) for local configuration. Never commit `.env` files to Git.

```env
# Optional local OpenAI key for AI Report generation
OPENAI_API_KEY=sk-proj-your-openai-api-key-here

# Opt-in flag to allow using the server's OPENAI_API_KEY fallback.
# Keep false on public deployments so visitors enter their own key in the UI.
ALLOW_SERVER_API_KEY=false

# Server bind host and port for run.py
HOST=127.0.0.1
PORT=8000
```

> **Note:** On a private local instance, set `ALLOW_SERVER_API_KEY=true` if you want the app to fall back to `OPENAI_API_KEY` from `.env` automatically. When deploying publicly, leave `ALLOW_SERVER_API_KEY=false` and omit `OPENAI_API_KEY` so users supply their own key in the sidebar.

---

## Running the Application

Launch the application using either of the following methods:

**Method 1: Via the launcher script** (`HOST` defaults to `127.0.0.1`, `PORT` defaults to `8000`)
```bash
python run.py
```

**Method 2: Directly via Shiny CLI**
```bash
python -m shiny run app/app.py --port 8000
```

Open your browser and navigate to:
```
http://127.0.0.1:8000
```

---

## Testing Suite

The repository includes a `pytest` test suite covering data math, robust ingestion, figure generation (CSV + synthetic Excel workbook), and security controls:

```bash
# Run all tests
python -m pytest tests/ -v

# Test data analysis and statistical logic
python -m pytest tests/test_analysis.py -v

# Test lipid string parsing and robust ingestion
python -m pytest tests/test_preprocessing.py -v

# Test plot return types (ensures all plots return valid Matplotlib Figures)
python -m pytest tests/test_plot_returns.py -v

# Test security headers/HSTS, Markdown XSS sanitization, CSV formula guards, upload limits & LLM guards
python -m pytest tests/test_security.py -v
```

---

## Security & Deployment Hardening

- **HTTP Security Headers (`SecurityHeadersMiddleware`)**: Wraps `app.starlette_app` to inject `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, `Cross-Origin-Opener-Policy: same-origin`, `Content-Security-Policy` (`frame-ancestors 'none'`, `object-src 'none'`), and `Strict-Transport-Security` when served behind HTTPS / `X-Forwarded-Proto: https`.
- **XSS & CSV Formula Protection**: `_sanitize_markdown_html()` escapes raw HTML tags and blocks `javascript:` / `vbscript:` / `data:` links before rendering LLM reports in `ui.markdown()`. `_sanitize_csv_df()` prefixes string cells, column headers, and indices starting with `=`, `+`, `-`, `@`, `\t`, or `\r` (preserving plain numeric strings such as `-2.5`) across CSV downloads to prevent spreadsheet formula injection (CWE-1236).
- **Upload & Parameter Validation**: `_validate_uploaded_files()` enforces allowed extensions (`.csv`, `.tsv`, `.txt`, `.xlsx`, `.xls` for datasets; `.csv`, `.tsv`, `.txt` for headers), non-empty files, a 50 MB per-file cap, and a 10-file limit. User inputs are clamped with `_safe_int` / `_safe_float` and verified against UI allowlists (`_validate_choice`, `plot_metadata`).
- **API Key & Cost Protection**: Server-side `OPENAI_API_KEY` fallback requires explicit `ALLOW_SERVER_API_KEY=true`. Per-session AI report rate limits enforce a 15-second cooldown, max 10 reports per session, an in-flight lock, prompt-injection system guards, and sanitized error messages (`app.sanitize_errors = True`).
- **Safe Error Reporting**: Plot handlers, upload warnings, ZIP export `ERROR_*.txt` notices, and LLM client exceptions display generic messages cleanly in the UI without exposing tracebacks or server file paths.

---

## Developer & AI Context Guide (Architecture & Pitfalls)

When extending this codebase or providing these files to an LLM, keep the following architectural decisions in mind:

### 1. Duplicate Column Handling in `df_p`
In `df_p`, column names represent **cohort mutations**, meaning replicate columns share identical names (e.g., `['WT', 'WT', 'WT', 'Mutant', 'Mutant']`). 
- **Rule**: Never slice `df_p` using a list of column names like `df_p[['WT', 'WT']]`. In Pandas, passing duplicate column names causes exponential column duplication.
- **Correct Pattern**: Slice by integer position (`df.iloc[:, ...]`) or drop non-abundance columns directly (`df.drop(columns=['Sample Name'], errors='ignore')`).

### 2. Reactive Gating (`_cohort_confirmed`)
All downstream calculations (`cl_data`, `us_data`, `pca_result`, etc.) and plots are gated behind `_cohort_confirmed()`. 
- Gated plots must check `if not _cohort_confirmed(): return _empty_plot(...)` or specify `"gated": True` in `plot_metadata`.
- Do not trigger heavy reactive calculations on `raw_df` upload; wait for user confirmation.

### 3. Matplotlib Figure Lifecycle & Thread Safety
Shiny runs asynchronously on a single event loop.
- The headless backend `matplotlib.use("Agg")` is enforced.
- Plots are registered as lambdas in `plot_registry` within `app.py`.
- Shiny's `@render.plot` automatically closes figures returned to it. However, if an error or exception occurs mid-render, figures must be cleanly disposed to prevent memory accumulation in Matplotlib's internal `_pylab_helpers.Gcf` registry.

### 4. Heavy Computation Gating (Replicate QC Matrix)
The Replicate Correlation Matrix computes a full Pearson correlation matrix across all replicates. For large datasets ($>5,000$ lipids, $>30$ samples), this is computationally intensive.
- It is gated behind a dedicated button: `input.btn_run_qc`. It should never be executed eagerly on tab visit.

### 5. AI Report Data Flow
`app/report_context.py` acts as a clean barrier between analytical data frames and LLM prompt generation:
1. Gathers outputs from `df_cohort()`, `pca_result()`, and `stat_result()`.
2. Encodes findings into a clean JSON schema (`experiment_overview`, `pca_clustering_findings`, `top_consistent_changes`, `calculated_limitations`).
3. Sends the JSON to `ReportGenerator` in `app/llm_service.py` with strict system constraints prohibiting speculative medical or biological claims.
