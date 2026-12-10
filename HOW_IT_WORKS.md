# How the Lipidomics Data Analysis App Works — Complete Step-by-Step Guide

Welcome! This document explains **everything** the Lipidomics Data Analysis application does, from the moment you open it to the moment you download your charts or generate an AI scientific report.

It is written so that **anyone—even with very little background in lipidomics, statistics, or programming—can follow along**, while still covering **every single tab, button, calculation, chart, table, and export option** in the application.

---

## Table of Contents

1. [Before You Start: Plain-English Glossary](#1-before-you-start-plain-english-glossary)
2. [The Big Picture: How Data Flows Through the App](#2-the-big-picture-how-data-flows-through-the-app)
3. [Step 1 — 📁 Upload Data (Loading, Cleaning, Missing Values & Cohort Mapping)](#3-step-1--upload-data)
4. [Step 2 — 📊 PCA (Big-Picture Similarity & Quality Control)](#4-step-2--pca)
5. [Step 3 — ⛓ Chain Length (Tail Size Analysis)](#5-step-3--chain-length)
6. [Step 4 — 〰 Unsaturation (Double Bonds / Fluidity Analysis)](#6-step-4--unsaturation)
7. [Step 5 — 🧬 Head Group (Normalized Lipid Families)](#7-step-5--head-group)
8. [Step 6 — 🫧 Lipid Class (Exact Subclasses)](#8-step-6--lipid-class)
9. [Step 7 — 📈 Statistics (Testing What Changed for Real vs. By Chance)](#9-step-7--statistics)
10. [Step 8 — 🔬 Lipid Explorer (Zooming Into One Specific Lipid)](#10-step-8--lipid-explorer)
11. [Step 9 — 🧫 Sub-groups (Storage Fats & Sphingolipids)](#11-step-9--sub-groups)
12. [Step 10 — 🔍 Insights (Automatic Top Biomarker Finder)](#12-step-10--insights)
13. [Step 11 — ✨ AI Report (Automatic Written Summary via ChatGPT)](#13-step-11--ai-report)
14. [Enlarging Plots & Downloading Figures (Everywhere in the App)](#14-enlarging-plots--downloading-figures-everywhere-in-the-app)
15. [Behind the Scenes: What Each Code File Does](#15-behind-the-scenes-what-each-code-file-does)

---

## 1. Before You Start: Plain-English Glossary

If you are new to lipidomics or statistics, keep these 10 simple ideas in mind as you read:

* **Lipids:** Fat molecules inside cells (like membrane building blocks and energy storage droplets).
* **Lipid Name (e.g., `PC 34:1` or `Cer d18:1/24:0`):** Every lipid has three key parts that the app automatically reads from its name:
  * **Head Group / Class (`PC`, `PE`, `SM`, `TG`, `Cer`):** The "type" or family of the lipid.
  * **Acyl Chain Length (`34`, or `18 + 24 = 42`):** How many carbon atoms long its fatty tails are (like short vs. long tails).
  * **Unsaturation (`1`, `2`, `0`):** How many double bonds (kinks) are in its tails. `0` = saturated (straight), `1–2` = monounsaturated, `3+` = polyunsaturated (very flexible/kinked).
* **Sample / Replicate:** One individual measurement tube (for example, `WT_1`, `WT_2`, `WT_3` are 3 repeat measurements of the same condition).
* **Cohort (also called `Mutation` in the code):** A biological group made up of multiple replicates (for example, `WT` = Healthy/Control, `CAS9` = Edited, `Treated` = Drug-treated).
* **Abundance:** How much of a lipid the mass spectrometer measured in a sample (the numbers inside your spreadsheet).
* **Control Cohort:** Your baseline/reference group (e.g., `WT` or `Control`) that other groups are compared against.
* **Fold Change (`log FC` or `log2 FC`):** How many times higher or lower something is compared to the Control. `0` means no change, positive (`+`) means higher than Control, and negative (`-`) means lower than Control.
* **Z-score:** How far above or below average a group is, measured in standard deviations. Red/positive = higher than average; Blue/negative = lower than average.
* **p-value & Adjusted p-value (FDR / Bonferroni / Holm–Sidak):** The probability that a difference happened purely by random luck. Smaller is stronger (usually `< 0.05` is considered "statistically significant"). "Adjusted" p-values tighten the rules when you run dozens of tests at once so you don't get fooled by false alarms.
* **NaN ("Not a Number"):** A blank or unreadable cell in your spreadsheet.

---

## 2. The Big Picture: How Data Flows Through the App

Think of the app as a 4-stage assembly line:

1. **Upload & Clean (`Upload Data`):** You drop in your Excel or CSV spreadsheet. The app finds the lipid names, throws away instrument clutter (retention times, formulas, non-lipid contaminants), checks for missing cells, and parses each lipid's Head Group, Chain Length, and Unsaturation.
2. **Group & Lock (`Cohort Mapping`):** The app guesses which columns belong to which experimental group (Cohort) and lets you fix or exclude any sample. Once you click **✅ Confirm Cohort Mapping**, all analytical tabs unlock.
3. **Explore & Test (`PCA` through `Insights`):** The app analyzes your data from every angle—big-picture clustering (PCA), tail lengths, double bonds, lipid families, statistical hypothesis tests, single-lipid lookups, and top biomarker discovery.
4. **Report & Export (`AI Report` + Toolbars):** Every chart can be zoomed up to 800%, downloaded individually in print-ready formats, bundled into a ZIP file per tab, or turned into a full written report by ChatGPT (`gpt-4o`).

---

## 3. Step 1 — 📁 Upload Data

This is the starting point. Nothing in the later statistical tabs runs until your data is loaded and your cohorts are confirmed here.

### A. Uploading Your Data File(s) (Left Sidebar)
1. **Upload CSV / XLS / XLSX file(s):**
   * Click **Browse** and select one or more `.csv`, `.xls`, or `.xlsx` files.
   * *Multiple files:* If your instrument exports one CSV per lipid class, you can upload all of them together—the app stacks their rows vertically into one combined dataset.
2. **WT vs. CAS9 mode (checkbox):**
   * If checked, cohort-level views (`df_cohort` and cohort PCA) filter down to only cohorts whose names contain `"wt"` or `"cas9"`, and auto-select `WT`/`CAS9` as the default control. *(Leave unchecked for general datasets.)*
3. **Replicate aggregation (`Mean`, `Median`, `Sum`):**
   * Controls how replicates belonging to the same cohort are combined into a single representative cohort value (`df_cohort`):
     * **Mean** *(default)*: Averages the replicates.
     * **Median**: Takes the middle value (resists extreme single-replicate outliers).
     * **Sum**: Adds replicates together.
4. **Filters (Left Sidebar):**
   * **Keep head groups (blank = all):** Pick specific lipid families (e.g., only `PC` and `PE`) to focus on. Leave empty to analyze everything.
   * **Min acyl chain length:** Drop lipids shorter than this carbon count (default `0`).
   * **Max unsaturation:** Drop lipids with more double bonds than this (default `99`).
   * **Remove blank samples (checkbox) + Blank threshold:** If checked, automatically drops any sample column whose total signal is weaker than `threshold × average sample total` (default `0.05`, i.e., 5% of the average sample). Useful for removing empty blank injections.
   * **Blank sample keywords (comma-separated):** Type words like `RAJU, blank, QC` to drop any sample column whose name contains those words (case-insensitive).
   * **Process / Apply Filters (button):** Re-runs all filters and updates the preview tables.

### B. Advanced / Emergency Preprocessing Options (First Card)
Use this only if your spreadsheet has an unusual layout (like raw MS-DIAL or Lipotype exports):
* **Lipid Species Column Name:** Type the exact column header containing lipid names (e.g., `Metabolite name`) if auto-detection doesn't pick the right one.
* **Header Row Offset (Skip N rows):** If your Excel/CSV has title notes or extra lines above the real column headers, enter how many top rows to skip.
* **Drop N initial metadata columns:** Force-drops the first *N* columns on the left (it protects your detected Lipid Species column so it won't accidentally delete it).
* **Excel Sheet Selection:** Once you upload an `.xls` or `.xlsx` file, this dropdown automatically lists all tabs/sheets inside the workbook so you can pick the right one.

### C. Optional Header File (Second Card)
If your sample columns are named things like `Sample1, Sample2, Sample3` (which don't say which cohort they belong to):
1. Upload a separate **Header CSV** where Row 1 has the sample names (`Sample1, Sample2...`) and another row has the cohort labels (`Control, Control, Treated...`).
2. Set **Row containing Cohorts (1-based index)** (default `2`, meaning the 2nd row of the Header CSV).
3. If you don't upload a Header CSV, the app infers cohorts directly from your data file's column names.

### D. Preprocessing Options & Missing Data Handling (Third Card)
1. **Enable robust preprocessing (switch, ON by default):**
   * Automatically finds the lipid name column (looking for names like `Metabolite name`, `Lipid species`, `Sample Name`, etc.).
   * Strips out ~25+ known non-abundance instrument columns (`Average Rt(min)`, `Average Mz`, `Adduct type`, `Formula`, `Ontology`, `InChIKey`, `SMILES`, `Total score`, etc.).
   * Drops columns that are `< 20%` numeric text or 100% empty/zero.
   * **Consolidates duplicate lipid rows:** If the same lipid name appears twice (for example across isomers or files), their abundances are summed into one row.
   * *If turned OFF:* Uses the simpler legacy file loader for already-clean tables.
2. **Keep only lipid species (checkbox, ON by default):**
   * Filters out non-lipid chemicals and junk entries (vitamins, `cholecalciferol`, `unknown`, `siloxane`, `phthalate`, `coq`, `unparsed`, etc.).
   * Removed compounds are **not lost**—they are displayed below in the **Others** table so you can inspect what was excluded.
3. **Missing Data Handling:**
   * **Missing value strategy (dropdown):**
     * **Smart Group-Aware Filter + Half-Minimum Imputation *(Recommended Default)*:** First removes ultra-noisy lipids that are missing in more than 50% of replicates across *every* cohort (note: if a lipid is 100% present in Mutant and 100% missing in Control, it is **kept** so true on/off biology is preserved). Then fills any remaining blank cells with **half of the smallest positive measurement** in the dataset.
     * **Ignore Missing (NaN) in Averages & Stats:** Keeps blank cells as `NaN` so cohort averages, boxplots, and statistical tests only use real measured values and skip missing replicates.
     * **Replace with 0 (Legacy):** Replaces every blank cell with `0`.
   * **Also treat 0 values as missing (checkbox, OFF by default):** Check this if your mass-spec software writes `0` instead of leaving cells blank when a lipid is undetected.
4. **Columns with Missing / Zero Data (Table):**
   * Immediately lists every sample column that has blank (`NaN`) or `0` cells, along with counts and percentages, so you can spot weak or failed injections at a glance.
5. **Preprocessing Report:**
   * A live bulleted summary showing which lipid column was found, how many sample and metadata columns were detected/removed, any non-numeric coercions, duplicate lipids merged, and how many missing cells were filtered or imputed.

### E. ★ Cohort / Group Mapping (Fourth Card)
1. **Confidence Badge:** Tells you how clearly the app understood your sample names:
   * 🟢 **Clear replicate naming detected** (≥ 80% confidence)
   * 🟡 **Ambiguous sample naming** (40%–79% confidence)
   * 🔴 **No clear replicates detected** (< 40% confidence — most samples look unique)
   * Next to it, a status pill shows **⏳ Not confirmed** or **✅ Confirmed**.
2. **Interactive Mapping Table:**
   * Has 4 columns: `Include` (True/False), `Sample` (original column name), `Cohort` (group label), and `Replicate`.
   * **You can double-click any cell to edit it!** Rename cohorts, merge groups, or set `Include` to `False` to exclude a bad sample.
3. **Buttons:**
   * **✅ Confirm Cohort Mapping:** Locks in your assignments and unlocks all downstream analyses and exports.
   * **↺ Reset to Auto-Detected:** Reverts any manual edits back to the original auto-detected table.
4. **Preview Tables at Bottom:**
   * **Processed / Filtered Data:** Shows up to the first 500 rows of your cleaned lipid metadata + abundances, with a **Download CSV** button (`filtered_data.csv`).
   * **Sample / Experiment Table:** Shows the final active `Exp → Mutation (Cohort) → Replicate` table.
   * **Others (Non-Lipid / Non-Parseable Compounds):** Lists any contaminants/non-lipids filtered out when *Keep only lipid species* is enabled.

---

## 4. Step 2 — 📊 PCA

**What PCA means in simple terms:** You may have hundreds of lipids per sample, which is impossible to visualize at once. **PCA (Principal Component Analysis)** compresses all those hundreds of lipids down into 2 or 3 summary axes (`PC1`, `PC2`, `PC3`) that capture the biggest differences across your samples. Samples that are close together on a PCA plot have similar overall lipid profiles; samples far apart are biologically distinct.

**How the app computes PCA:** It normalizes every replicate sample so all samples have the same total lipid sum (removing tube-to-tube loading differences), applies log₂(`x + 1`) scaling so massive lipids don't drown out smaller ones, standardizes each lipid (`StandardScaler`), and fits **one unified replicate-level PCA**. Cohort points in the 2D/3D plots are the exact averages (centroids) of their replicates in that same PCA space.

### Plots & Controls on the PCA Tab
1. **Explained Variance:** Bar chart + cumulative dashed line showing what percentage of total dataset variation `PC1`, `PC2`, and `PC3` explain.
2. **PCA — 2D Scores (PC1 vs PC2):** Plots each **cohort centroid** on PC1 vs. PC2.
3. **PCA — 3D Scores:** Plots cohort centroids in 3D (`PC1`, `PC2`, `PC3`) to reveal separation that might be hidden in 2D.
4. **PCA — Replicate Scatter with 95% Confidence Ellipses:** *(Requires Cohort Confirmation)* Plots **every individual replicate** colored by cohort, labeled with its sample name, surrounded by dashed **95% confidence ellipses** (using the 2D χ² 95% radius ≈ 2.45) when a cohort has ≥ 2 replicates. Tight, separated ovals mean clean, reproducible groups; overlapping or huge ovals mean noisy replicates or similar cohorts.
5. **PCA — Scree Plot:** Line plot of variance explained per PC with a 5% reference line (helps judge how many PCs carry meaningful signal).
6. **PCA — Top Lipid Loadings per Component:** Horizontal bar charts for `PC1`, `PC2`, and `PC3` showing the **top 15 lipid species** pushing samples positively (blue) or negatively (red) along each axis—helping you answer *"Which specific lipids actually caused Cohort A and Cohort B to separate?"*
7. **Cohort Clustering Dendrogram:** *(Requires Cohort Confirmation)* A family-tree diagram (Ward hierarchical clustering on standardized full lipid profiles) showing which cohorts are closest neighbors overall.
8. **Replicate Correlation Matrix (QC):** *(Requires Cohort Confirmation + Button Click)*
   * Because comparing every replicate against every other replicate can take a while on huge datasets, this chart waits until you click **Run QC (Replicate Correlation)**.
   * Draws a green-yellow-red heatmap of **Pearson correlation (`r`)** between every pair of replicates, with colored boxes outlining replicates that belong to the same cohort. Ideally, replicates inside the same colored box should be dark green (`r > 0.90`).
9. **Downloads Card:**
   * **PCA Scores CSV** (`pca_scores.csv`)
   * **Explained Variance CSV** (`pca_variance.csv`)

---

## 5. Step 3 — ⛓ Chain Length

This tab groups lipids by their **total Acyl Chain Length** (number of carbons in their fatty tails, automatically summing multi-chain notations like `Cer d18:1/24:0` → `42` or `PC 16:0_18:1` → `34`). All plots here require Cohort Confirmation.

1. **KDE / Histogram — Chain Length Distribution:** Smooth density curves + translucent histograms (weighted by lipid abundance) comparing which tail lengths dominate in each cohort.
2. **Z-score Heatmap:** Shows for each chain length whether a cohort is higher (red) or lower (blue) than the cross-cohort average.
3. **Correlation Matrix:** Shows which chain lengths rise and fall together across cohorts (`+1` red = move together, `-1` blue = move opposite).
4. **Proportions Heatmap:** Shows what fraction of each cohort's total lipid pool comes from each chain length (columns add up to 1.0).
5. **Fold Change vs Control (with Control selector):** Select your baseline cohort (`cl_ctrl`) to see `ln(Cohort / Control)` per chain length (red = increased vs. control, blue = decreased).
6. **Gaussian Fit — Chain Length Distribution:** Fits smooth bell curves (trying a two-peak double-Gaussian first, falling back to a single Gaussian) onto each cohort's chain-length histogram, marking peak centers (`μ`) to spot shifts toward shorter or longer tails.
7. **Odd-Chain Lipid Fraction by Cohort:** Bar chart showing the percentage of total abundance coming from **odd-numbered carbon chains** (e.g., C15, C17, C31, C33).
8. **Odd-Chain Length KDE:** Density curve zoomed exclusively on odd-chain lipids.
9. **Chain Length Distribution Outliers (Table):** Ranks every cohort by **Jensen–Shannon divergence** (how different its chain-length distribution is from the overall average across all cohorts). Rank 1 = most unusual chain-length profile.
10. **Chain-Length Threshold Head Group Breakdowns (3 Heatmaps):**
    * **Head Groups — Chain Length ≥ 50:** Which lipid families make up very-long-chain lipids (mostly TGs / storage lipids).
    * **Head Groups — Chain Length ≤ 30:** Which lipid families make up medium/short-chain lipids.
    * **Head Groups — Chain Length ≤ 20:** Which lipid families make up very short-chain lipids (often lyso-lipids or free fatty acids).

---

## 6. Step 4 — 〰 Unsaturation

This tab groups lipids by their **number of double bonds** (`0`, `1`, `2`, `3`, ...), which controls cell membrane fluidity, stiffness, and susceptibility to oxidation. All plots require Cohort Confirmation.

1. **KDE / Histogram — Unsaturation Distribution:** Abundance-weighted distribution of double-bond counts across cohorts.
2. **Z-score Heatmap:** Highlights which unsaturation levels are unusually high or low in each cohort.
3. **Correlation Matrix:** Shows how different double-bond levels co-vary across cohorts.
4. **Proportions Heatmap:** Fraction of each cohort's total lipidome at each double-bond count.
5. **Fold Change vs Control (with Control selector `us_ctrl`):** Log fold change of each double-bond count compared to your chosen control.
6. **Saturation-Category Head Group Heatmaps (3 Heatmaps):**
   * **Saturated (0 db):** Head-group proportions among completely saturated lipids.
   * **Monounsaturated (1–2 db):** Head-group proportions among lipids with 1 or 2 double bonds.
   * **Polyunsaturated (≥3 db):** Head-group proportions among polyunsaturated lipids (3 or more double bonds).

---

## 7. Step 5 — 🧬 Head Group

This tab analyzes **normalized lipid head-group families** (`Head Group 2`, where numbered variants like `GD1` are grouped into `GD`, `HexCer` becomes `Hex_Cer`, and ether/plasmalogen variants like `PC O` and `PE P` are kept distinct). All plots require Cohort Confirmation.

1. **Head Group Distribution (Donut):** Overall average percentage of each head group across the dataset. Any group below `3%` is bundled into a grey **Other** slice and listed cleanly at the bottom.
2. **Z-score Heatmap:** Shows which head groups are elevated or depleted in each cohort relative to the overall mean.
3. **Correlation Matrix:** Shows which lipid families rise and fall together across cohorts (for example, `TG` and `DG` moving together).
4. **Fold Change vs Control (with Control selector `hg_ctrl`):** Log fold change of every head group relative to your selected control cohort.
5. **Proportions Heatmap:** Relative abundance share of every head group in each cohort.
6. **Bar Plot — Selected Head Group by Cohort (with Head Group selector `hg_bar_group`):** Pick any single head group (e.g., `PC` or `TG`) to compare its summed abundance side-by-side across all cohorts.

---

## 8. Step 6 — 🫧 Lipid Class

While **Head Group** uses normalized family names (`Head Group 2`), **Lipid Class** uses the **exact un-normalized class names** (`Head Group`) before subclass merging. All plots require Cohort Confirmation.

1. **Lipid Class Distribution (Pie):** Overall average breakdown across all exact lipid classes (classes `< 3%` are grouped into **Other** and itemized underneath).
2. **Z-score Heatmap:** Cross-cohort standardized shifts per exact lipid class.
3. **Normalised Proportions Heatmap:** Relative composition of every lipid class per cohort.
4. **Fold Change vs Control (with Control selector `lc_ctrl`):** Log fold change of each class vs. your selected control.

---

## 9. Step 7 — 📈 Statistics

This tab runs formal **statistical hypothesis tests** to tell you which differences between cohorts are statistically reliable rather than random replicate noise.

### How It Calculates Statistics
For your chosen grouping variable (`Head Group 2`, `Acyl Chain Length`, or `Unsaturation`):
1. Each individual replicate is normalized by its total abundance (removing sample-loading differences).
2. Lipid abundances inside each bin (e.g., all `PC` lipids) are summed **per replicate**.
3. Values are scaled (`× 1,000,000`) and `log2(x + 1)` transformed.
4. Tests are then run across the real biological/technical replicates in each cohort.

### Controls (Left Sidebar)
* **Group variable:** `Head Group 2`, `Chain Length`, or `Unsaturation`.
* **Significance level (α):** Default `0.05` (5% false-positive cutoff).
* **Multiple testing correction:**
  * **Holm–Sidak** *(default)*
  * **Bonferroni** (strictest)
  * **Benjamini–Hochberg (FDR)** (balanced discovery control)
* **Control cohort (for per-bin tests):** Reference group for targeted comparisons and the Volcano plot.
* **Run Analysis (button):** Executes all tests and generates the tables and Volcano plot.

### Outputs
1. **One-Way ANOVA Results (`tbl_anova` + `Download ANOVA CSV`):** Tests whether *at least one* cohort differs from the others for each bin (`level`, `F`, `PR(>F)` p-value, `n_groups`).
2. **Pairwise Post-hoc (corrected) (`tbl_posthoc` + `Download Post-hoc CSV`):** For every bin that passed ANOVA (`PR(>F) <= α`), compares **every pair of cohorts** (`Group1` vs. `Group2`) using Welch's t-test and applies your selected multiple-testing correction (`t-stat`, `pval`, `p_adj`, `reject`).
3. **Per-Bin t-test vs Control (`tbl_pw_stat` + `Download Per-Bin CSV`):** Directly compares each non-control cohort against your chosen **Control cohort** using Welch's t-test with multiple-testing correction (`Cohort`, `t-stat`, `pval`, `p_adj`, `significant`).
4. **Volcano Plot (`plt_volcano`):**
   * X-axis = **log₂ Fold Change** (how big the change is: left = down, right = up).
   * Y-axis = **−log₁₀(adjusted p-value)** (how statistically confident it is: higher = stronger).
   * Points passing both cutoffs (`p_adj < 0.05` and `|log2 FC| > 1.0`) are highlighted in color and labeled; non-significant points stay grey.

---

## 10. Step 8 — 🔬 Lipid Explorer

Want to double-check **one single lipid molecule** (for instance, a hit from PCA Loadings or Insights) to make sure an average wasn't skewed by one weird replicate?

* **Select Lipid (searchable dropdown):** Pick any individual lipid species in your filtered dataset (e.g., `PC 34:1`).
* **Per-Lipid Abundance — Box / Strip Plot (`plt_lipid_box`):** Draws a box plot (showing the median line and middle 50% spread) overlaid with **individual dots for every replicate** across every cohort. You can instantly see if all replicates agree tightly or if 1 outlier is dragging the average.

---

## 11. Step 9 — 🧫 Sub-groups

Dedicated deep-dive panels for two biologically important lipid superfamilies (requires Cohort Confirmation and a selected **Control cohort** `sg_ctrl`):

1. **Storage Lipids (MADAG):** Filters to neutral/energy-storage lipids (`MAG`, `DAG`, `TAG`, `MAG-O`, `DAG-O`, `TG`, `DG`, `MG`) and renders:
   * **Proportions Heatmap**
   * **Log Fold Change Heatmap**
   * **Z-score Heatmap**
2. **Sphingolipids:** Filters to structural/signaling sphingolipids (`Cer`, `HexCer`, `Hex_Cer`, `SM`, `GM`, `GD`, `GT`, `Hex2Cer`, `LacCer`, `Gb3`) and renders:
   * **Proportions Heatmap**
   * **Log Fold Change Heatmap**
   * **Z-score Heatmap**

---

## 12. Step 10 — 🔍 Insights

Automatically hunts through all individual lipid species to surface the top candidate biomarkers without needing to inspect heatmaps manually.

### Controls (Left Sidebar)
* **Control cohort (`ins_ctrl`):** Reference baseline.
* **Top N lipids (`ins_top_n`):** How many top lipids to list (default `20`, range `5–100`).
* **Run Insights (button):** Computes both tables below.

### Output Tables
1. **Universally Changed Lipids (`tbl_global_changes` + `Download CSV`):**
   * Finds lipids that changed in the **exact same direction** (`sign_consistency == 1.0` — either increased in *every* non-control cohort or decreased in *every* non-control cohort) and ranks the top *N* by average `|log2 FC|`.
2. **Mutation-Specific Signatures (`tbl_specific_changes` + `Download CSV` + `Filter by mutation` dropdown):**
   * Finds lipids that shifted strongly in **one specific cohort** while staying near baseline in all others, ranked by **Specificity Score** (`|log2FC_cohort| / (mean|log2FC_others| + 1e-6)`). Use the **Filter by mutation** selector to inspect one cohort at a time.

---

## 13. Step 11 — ✨ AI Report

Automatically turns your analysis into a structured, multi-section written report powered by **OpenAI (`gpt-4o`)**.

### Controls (Left Sidebar)
* **OpenAI API Key:** Paste your OpenAI key (or set `OPENAI_API_KEY` in your environment). *(If no key is found, you receive an error notice asking for a key; `ReportGenerator` also contains a local simulator fallback if called without a key.)*
* **Target Audience:**
  * **Layperson:** High-school-biology friendly analogies, avoids heavy jargon and raw p-values, focuses on big-picture patterns.
  * **Clinician:** Actionable profile shifts, directional consistency, and key outliers.
  * **Researcher:** Formal peer-reviewed journal Results-section style using exact lipid nomenclature, `log2 FC`, PCA variance, and adjusted p-values.
* **Generate Report (button):** Streams the report live into the page.
* **Downloads:** **Download Markdown (`.md`)** (`lipidomics_report.md`) and **Download Text (`.txt`)** (`lipidomics_report.txt`).

### How It Prevents AI Hallucinations
Instead of sending raw spreadsheets to the AI (where LLMs often miscalculate or invent numbers), [report_context.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/app/report_context.py) first builds a **verified JSON summary** containing:
* Exact sample counts, lipid species counts, and replicates per cohort
* PCA variance explained and most distinct/similar cohort pairs
* Top universally changed lipids and cohort-specific outliers (`log2 FC`)
* Automated summaries of Chain Length, Unsaturation, Lipid Class, Head Group, and Odd-Chain presence
* Statistical confidence counts (`p < 0.05` and surviving adjusted p-values if **Run Analysis** was pressed in the Statistics tab)
* Automated **Limitations** (e.g., warns if any cohort has `< 3` replicates, if no control baseline was chosen, or if formal statistics weren't run)

The system prompt in [llm_service.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/app/llm_service.py) strictly instructs the model to report **only** numbers present in that JSON, avoid inventing biological pathways/disease claims, and switch to purely descriptive language if statistics have not been run.

---

## 14. Enlarging Plots & Downloading Figures (Everywhere in the App)

Every single plot card across Tabs 2–9 includes two built-in ways to inspect and export figures:

1. **Per-Plot Toolbar (`Export ▾` button below each chart):**
   * **Enlarge Plot:** Opens a full-width modal popup with an **Enlarge Scale** slider (**100% to 800%**). Non-heatmaps render as crisp vector **SVG** (never blurry at 800%); heatmaps render at **600 DPI PNG**.
   * **Single-File Downloads:** Download that specific plot in:
     * **PNG (300 DPI)** — standard presentations / documents
     * **PNG (600 DPI)** — high-resolution publication raster
     * **PDF (Vector)** — editable in Illustrator / Affinity / Inkscape
     * **SVG (Vector)** — web & vector graphics
     * **EPS (Vector - No Transparency)** — journal submission format
2. **Tab-Wide Bulk Export (`📦 Bulk Export` bar at top of Tabs 2–9):**
   * Choose your preferred format (`PNG 300 DPI`, `PNG 600 DPI`, `PDF`, `SVG`, or `EPS`) and click **Download All (ZIP)**.
   * Packages every unlocked chart on that tab into a single `.zip` archive (`lipidomics_<tab>_plots.zip`).
   * *Safety note:* If you haven't confirmed cohorts yet, gated plots are skipped; on the PCA tab, the heavy Replicate Correlation QC matrix stays skipped until you click **Run QC** so bulk downloads don't unexpectedly freeze.

---

## 15. Behind the Scenes: What Each Code File Does

If you hand your project to a developer or another AI, here is the exact role of each file:

| File | Plain-English Role |
| :--- | :--- |
| [run.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/run.py) | Simple launcher script (`python run.py` starts the web server). |
| [app/app.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/app/app.py) | **The Website & Wiring:** Defines all 11 tabs, sidebars, buttons, editable tables, modal zoom popup, individual/ZIP downloads, and reactive updates that connect user clicks to calculations. |
| [app/preprocessing.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/app/preprocessing.py) | **The Cleaner & Translator:** Reads messy Excel/CSV exports, detects lipid columns, strips instrument metadata, handles missing (`NaN`) and `0` values, parses lipid names (including summing multi-chain tails), filters non-lipids, and guesses cohort groupings. |
| [app/analysis.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/app/analysis.py) | **The Math & Chart Engine:** Performs normalization, `log2` scaling, unified PCA, clustering, Gaussian fits, odd-chain/subgroup calculations, ANOVA/post-hoc/Welch t-tests, top biomarker summaries, and generates all 45 Matplotlib/Seaborn figures. |
| [app/report_context.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/app/report_context.py) | **The Fact-Checker for AI:** Converts all statistical tables, PCA distances, and trends into a strict JSON summary with limitations before the AI ever sees it. |
| [app/llm_service.py](file:///C:/Users/Hayag/Projects/lipds-new-anti/app/llm_service.py) | **The AI Writer:** Sends the verified JSON summary to OpenAI (`gpt-4o`) with audience instructions and streams the markdown report back to the browser. |
| `tests/` | Automated checks verifying lipid parsing, statistical functions, preprocessing edge cases, and that every plot function returns a valid figure. |
