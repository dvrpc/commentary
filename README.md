# Commentary: Comment Preprocessing & Deduplication Tool

This repository provides a Python CLI tool for preprocessing text data (e.g., public comments) by:

- Redacting personally identifiable information (PII)
- Normalizing text for deduplication
- Grouping near-duplicate comments
- Generating analyst review sheets
- Producing canonical comment sets based on review

## Installation & Setup

### 1. Clone and Navigate

```bash
git clone https://github.com/dvrpc/commentary.git
cd commentary
```

### 2. Create & Activate Virtual Environment

It is recommended to use a virtual environment to isolate dependencies.

```bash
# Create venv
python -m venv .venv

# Activate (Linux/Mac)
source .venv/bin/activate

# Activate (Windows)
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Install dependencies using the included `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Install spaCy Model

The tool uses spaCy's Named Entity Recognition (NER) for name redaction. Install the small English model:

```bash
python -m spacy download en_core_web_sm
```

---

## Usage

The CLI is built with [Click](https://click.palletsprojects.com/) and exposes multiple subcommands.

Install the package locally to expose the `commentary` command:

```bash
pip install .
```

Run with `--help` for details:

```bash
commentary --help
```

Below is a detailed list of available commands, options, and global settings.

---

### Global Options

These options apply to **all commands**.

| Option            | Description                                                                                                                                                                      |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--base-dir PATH` | Base directory for input/output files. Defaults to the current working directory. All relative paths (input CSVs, whitelist, output directories) are resolved against this path. |

**Example:**

```bash
commentary --base-dir /data/comments clean input.csv --out-dir cleaned
```

This resolves:

- Input CSV → `/data/comments/input.csv`
- Output dir → `/data/comments/cleaned/`
- Whitelist → `/data/comments/whitelist.json` (if provided)

---

### 1. Redact PII & Normalize - `commentary clean`

Redact PII from comments and produce a cleaned CSV with redacted text, detected PII, and normalized text for grouping.

**Usage:**

```bash
commentary clean INPUT_CSV [OPTIONS]
```

**Arguments:**

- `INPUT_CSV` _(required)_ – Path to the input CSV file containing comments.

**Options:**
| Option | Default | Description |
|-------|---------|-------------|
| `--out-dir PATH` | `out` | Directory to write outputs (created if missing). |
| `--id-col TEXT` | `comment_id` | Column name for unique comment IDs. |
| `--text-col TEXT` | `raw_text` | Column name for raw comment text. |
| `--whitelist FILE` | – | Path to `whitelist.json` (list or dict). |
| `--whitelist-types TEXT` | `name` | Comma-separated types that honor whitelist (subset of: `name,address,zip,url,phone,email`). |
| `--spacy-model TEXT` | `en_core_web_sm` | spaCy model for NER-based name redaction. |
| `--keep-urls / --redact-urls` | `--redact-urls` | Whether to keep URLs in the text (emails inside URLs are still redacted). |
| `--redact-types TEXT` | `email,phone,url,address,zip,name` | Comma-separated categories to redact. |
| `--keep-names / --redact-names` | `--redact-names` | Do not redact names. |
| `--keep-emails / --redact-emails` | `--redact-emails` | Do not redact emails. |
| `--keep-phones / --redact-phones` | `--redact-phones` | Do not redact phone numbers. |
| `--keep-addresses / --redact-addresses` | `--redact-addresses` | Do not redact street addresses and PO Boxes. |
| `--keep-zips / --redact-zips` | `--redact-zips` | Do not redact ZIP codes. |
|`--extra-cols TEXT` | -- | Comma-separated list of extra source columns to preserve in `cleaned_comments.csv`. |

**Output:**  
Creates `<out-dir>/cleaned_comments.csv` with columns:

- `comment_id`, `raw_text`, `redacted_text`, `pii_hits`, `normalized_text`, `extra columns`

---

### 1a. Normalize Names - `commentary normalize-names`

Standardize person names in the "from" field and text column. Uses a persistent conversion map (`name_conversion_map.json`) so staff
only review each unique name once. Names in the whitelist are ignored and left unchanged.

**Usage:**

```bash
commentary normalize-names [OPTIONS]
```

**Options:**

| Option                   | Default                    | Description                                                                             |
| ------------------------ | -------------------------- | --------------------------------------------------------------------------------------- |
| `--cleaned FILE`         | `out/cleaned_comments.csv` | Input CSV from the `clean` command.                                                     |
| `--out-dir PATH`         | `out`                      | Directory to write outputs and conversion map.                                          |
| `--from-col TEXT`        | `from`                     | Column to use as the "From" field for normalization (e.g. `author`).                    |
| `--text-col TEXT`        | `redacted_text`            | Column containing comment text to normalize.                                            |
| `--extra-cols TEXT`      | --                         | Comma-separated list of extra columns to preserve in the normalized output.             |
| `--whitelist FILE`       | `whitelist.json`           | Path to `whitelist.json` (names here are never converted).                              |
| `--auto / --interactive` | `--interactive`            | Run automatically without prompts (`--auto`) or review interactively (`--interactive`). |

**Interactive Review:**
For each new name found (not in the whitelist or map):

- `y` -- Accept suggested conversion (`John Smith → J Smith`)
- `n` -- Reject (keep original)
- `m` -- Modify (enter a custom normalization)

**Output:**
Creates:

- `<out-dir>/normalized_comments.csv` -- includes original and
  normalized fields
- `<out-dir>/name_conversion_map.json` -- persistent mapping of reviewed
  names

---

### 2. Review Redacted Values - `commentary list-redacted`

Display redacted values from `cleaned_comments.csv` and optionally add selected ones to the whitelist.

**Usage:**

```bash
commentary list-redacted [OPTIONS]
```

**Options:**
| Option | Default | Description |
|-------|---------|-------------|
| `--cleaned FILE` | `out/cleaned_comments.csv` | Cleaned comments CSV to review. |
| `--unique / --all` | `--unique` | Show unique redacted values or all occurrences. |
| `--whitelist FILE` | `whitelist.json` | Whitelist file to read/write. |
| `--interactive / --no-interactive` | `--interactive` | Open a checkbox menu to add selected values to whitelist. |

**Output:**  
Updates whitelist file with selected values.

---

### 3. Group Similar Comments - `commentary group`

Cluster near-duplicate comments based on similarity using TF-IDF.

**Usage:**

```bash
commentary group [OPTIONS]
```

**Options:**
| Option | Default | Description |
|-------|---------|-------------|
| `--cleaned FILE` | `out/cleaned_comments.csv` | Path to cleaned comments CSV. |
| `--out-dir PATH` | `out` | Directory for outputs. |
| `--high-thresh FLOAT` | `0.95` | Cosine similarity threshold to always group. |
| `--med-thresh FLOAT` | `0.85` | Lower similarity threshold for token-overlap check. |
| `--min-shared-frac FLOAT` | `0.80` | Minimum shared token fraction to group at `med-thresh`. |

**Output:**  
Creates `<out-dir>/grouping_members.json`.

---

### 4. Generate Review Sheet - `commentary review-export`

Generate a review sheet (`dedupe_review.csv`) for analysts to mark which groups to merge.

**Usage:**

```bash
commentary review-export [OPTIONS]
```

**Options:**
| Option | Default | Description |
|-------|---------|-------------|
| `--cleaned FILE` | `out/cleaned_comments.csv` | Cleaned comments CSV. |
| `--groups-json FILE` | `out/grouping_members.json` | Groups file from `group` command. |
| `--out-dir PATH` | `out` | Output directory. |
| `--preview-members INT` | `10` | How many member IDs to preview per group. |

**Output:**  
Creates `<out-dir>/dedupe_review.csv`.

---

### 5. Finalize Grouping - `commentary finalize`

Produce final group membership tables after analyst review.

**Usage:**

```bash
commentary finalize [OPTIONS]
```

**Options:**
| Option | Default | Description |
|-------|---------|-------------|
| `--cleaned FILE` | `out/cleaned_comments.csv` | Cleaned comments CSV. |
| `--groups-json FILE` | `out/grouping_members.json` | Group membership file. |
| `--review-csv FILE` | `out/dedupe_review.csv` | Analyst review CSV. |
| `--out-dir PATH` | `out` | Directory to write final outputs. |

**Output:**

- `<out-dir>/comment_groups.csv` (all members with group_id and representative flag)
- `<out-dir>/canonical_comments.csv` (representative comment text per approved group)

---

## Example Workflow

```bash
# 1. Clean and redact
commentary clean data/comments.csv --out-dir out

# 2. Review redacted values, update whitelist
commentary list-redacted --cleaned out/cleaned_comments.csv --interactive

# 3. Regenerate cleaned file if whitelist updated
commentary clean data/comments.csv --out-dir out

# 4. Group duplicates
commentary group --cleaned out/cleaned_comments.csv --out-dir out

# 5. Generate analyst review sheet
commentary review-export --cleaned out/cleaned_comments.csv --groups-json out/grouping_members.json

# 6. After analyst review, finalize groups
commentary finalize --cleaned out/cleaned_comments.csv --groups-json out/grouping_members.json --review-csv out/dedupe_review.csv
```

---

## Notes

- **Whitelist format:** `whitelist.json` can be a simple list (for names) or a dictionary with keys `name`, `address`, `zip`, `url`, `phone`, `email`.
- **spaCy model optional:** If `en_core_web_sm` is not installed, name redaction will be skipped (with a warning).
- **Reproducibility:** Ensure you re-run `clean` after updating whitelist for changes to take effect.
