import json
import re
import sys
import platform
from pathlib import Path
from typing import Any, Dict, List, Tuple
import questionary
import click
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------- spaCy (lazy load so 'clean' works even if model missing) ----------
_nlp = None
def get_nlp(model_name: str = "en_core_web_sm"):
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load(model_name)
        except Exception as e:
            click.echo(
                f"[warn] Could not load spaCy model '{model_name}'. "
                f"Name redaction via NER will be skipped. ({e})",
                err=True,
            )
            _nlp = None
    return _nlp

# ------------------- Redaction patterns -------------------
ALL_REDACT_TYPES = {"email", "phone", "url", "address", "zip", "name"}
EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"""
    (?:
        (?<!\d)
        (?:\+?1[\s\-\.])?
        (?:\(?\d{3}\)?[\s\-\.])
        \d{3}[\s\-\.]\d{4}
        (?!\d)
    )
""", re.VERBOSE)
URL_RE = re.compile(r"\bhttps?://[^\s]+", re.IGNORECASE)
POBOX_RE = re.compile(r"\bP\.?\s*O\.?\s*Box\s+\d+\b", re.IGNORECASE)
STREET_RE = re.compile(r"\b(\d{1,6}\s+(?:[A-Za-z0-9.\-]+\s){0,4}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Lane|Ln|Dr|Drive|Ct|Court)\.?)\b", re.IGNORECASE)
ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")

REDACTION_TOKENS = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "url": "[REDACTED_URL]",
    "address": "[REDACTED_ADDRESS]",
    "zip": "[REDACTED_ZIP]",
    "name": "[REDACTED_NAME]",
}

# ------------------- Utilities -------------------
def resolve_path(base: Path, path_str: str, must_exist: bool = False, description: str = None) -> Path:
    """
    Resolve a path relative to the base directory unless it's absolute.
    Optionally check existence and raise ClickException if missing.

    Args:
        base: The base directory (from ctx.obj["BASE_DIR"])
        path_str: The path string from CLI option
        must_exist: If True, verify that the file exists
        description: Optional label to print ("Using cleaned file:")

    Returns:
        Resolved absolute Path object
    """
    p = Path(path_str)
    resolved = p if p.is_absolute() else base / p

    if description:
        click.echo(f"[info] Using {description}: {resolved}")

    if must_exist and not resolved.exists():
        cwd = Path.cwd()
        msg = f"\n[error] File not found: {resolved}\n"
        msg += f"Current working directory: {cwd}\n"
        msg += f"Base directory: {base}\n"
        if platform.system().lower().startswith("win") and " " in str(base):
            msg += (
                "\n[hint] It looks like your base path contains spaces. "
                "In Windows CMD or PowerShell, make sure to quote the path, e.g.:\n"
                f'  --base-dir "{base}"\n'
            )
        raise click.ClickException(msg)

    return resolved

def normalize_for_dedupe(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.strip()
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return s

def redact_regex(
    text: str,
    wl: Dict[str, set],
    enabled_types: set,
    *,
    keep_urls: bool = False,
    active_types: set = ALL_REDACT_TYPES
) -> Tuple[str, List[Dict[str, Any]]]:
    hits = []
    def sub(pattern, label, t):
        if label not in active_types:
            return t  # skip this category entirely
        def repl(m):
            val = m.group(0)
            if label in enabled_types and val in wl.get(label, set()):
                return val
            hits.append({"type": label, "value": val, "start": m.start(), "end": m.end()})
            return REDACTION_TOKENS[label]
        return pattern.sub(repl, t)

    t = text
    # redact email first (captures emails in URLs)
    t = sub(EMAIL_RE, "email", t)
    t = sub(PHONE_RE, "phone", t)
    # keep_urls overrides url redaction regardless of active_types
    if not keep_urls:
        t = sub(URL_RE, "url", t)
    t = sub(POBOX_RE, "address", t)
    t = sub(STREET_RE, "address", t)
    t = sub(ZIP_RE, "zip", t)
    return t, hits

def redact_spacy_names(text: str, wl: Dict[str, set], model_name: str, active_types: set = ALL_REDACT_TYPES) -> Tuple[str, List[Dict[str, Any]]]:
    if "name" not in active_types:
        return text, []
    nlp = get_nlp(model_name)
    if nlp is None or not text:
        return text, []
    doc = nlp(text)
    spans = []
    for ent in doc.ents:
        if ent.label_ == "PERSON" and ent.text.strip() not in wl.get("name", set()):
            spans.append((ent.start_char, ent.end_char, "name", ent.text))
    spans.sort(key=lambda x: x[0], reverse=True)
    hits, red = [], text
    for start, end, label, val in spans:
        hits.append({"type": label, "value": val, "start": start, "end": end})
        red = red[:start] + REDACTION_TOKENS[label] + red[end:]
    return red, hits

def redact_text(
    text: str,
    wl: Dict[str, set],
    enabled_types: set,
    spacy_model: str,
    *,
    keep_urls: bool = False,
    active_types: set = ALL_REDACT_TYPES
):
    t1, h1 = redact_regex(text, wl, enabled_types, keep_urls=keep_urls, active_types=active_types)
    t2, h2 = redact_spacy_names(t1, wl, spacy_model, active_types=active_types)
    return t2, h1 + h2

def load_whitelist(path: Path) -> Dict[str, set]:
    """Returns dict of sets by type; supports legacy list (names only)."""
    out = {"name": set(), "address": set(), "zip": set(), "url": set(), "phone": set(), "email": set()}
    if not path or not path.exists():
        return out
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        out["name"] = set(data)
        return out
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and k in out:
                out[k] = set(v)
    return out

def convert_name(name: str) -> str:
    """
    Convert a name into `FirstInitial Lastname` format if possible.

    Rules:
      - If only one token: keep it as-is ("John" -> "John")
      - If two or more tokens:
          * Use the first initial
          * Use the *last non-stopword* token as the last name
      - Stopwords (ignored when deciding last name):
          e.g. 'de', 'del', 'la', 'van', 'von', 'da', 'dos', 'the'
      - Punctuation like '.' or ',' is stripped
    """
    if not name:
        return name

    # Split into tokens and clean punctuation
    tokens = [re.sub(r"[^\w\-]", "", t) for t in name.strip().split() if t.strip()]
    if not tokens:
        return name

    if len(tokens) == 1:
        return tokens[0]  # Single word: leave as-is

    # Common particles / stopwords that appear in multi-part names
    stopwords = {"de", "del", "la", "las", "los", "van", "von", "da", "dos", "the"}

    first = tokens[0]
    # Walk backwards to find the last non-stopword
    last = None
    for t in reversed(tokens[1:]):  # skip first name
        if t.lower() not in stopwords:
            last = t
            break
    if not last:
        last = tokens[-1]

    return f"{first[0]} {last}"


def review_names(candidates, existing_map):
    mapping = dict(existing_map)

    for name in sorted(candidates):
        if name in mapping:
            continue  # already handled

        suggested = convert_name(name)
        click.echo(f"\nName: {name}")
        click.echo(f"Suggested: {suggested}")
        choice = click.prompt("Apply? (y = yes, n = no, m = modify)", type=str, default="y")

        if choice.lower().startswith("y"):
            mapping[name] = suggested
        elif choice.lower().startswith("n"):
            mapping[name] = name
        elif choice.lower().startswith("m"):
            custom = click.prompt("Enter custom normalization", type=str)
            mapping[name] = custom.strip() if custom.strip() else name
        else:
            click.echo("[warn] Invalid choice — keeping original")
            mapping[name] = name

    return mapping


# ------------------- Grouping -------------------
def build_groups(texts: List[str], high: float, med: float, min_shared: float) -> List[List[int]]:
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=2)
    X = vec.fit_transform(texts)
    sim = cosine_similarity(X)
    n = len(texts)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    token_sets = [set(t.split()) for t in texts]
    for i in range(n):
        for j in range(i+1, n):
            s = sim[i, j]
            if s >= high:
                union(i, j)
            elif s >= med:
                A, B = token_sets[i], token_sets[j]
                if not A or not B:
                    continue
                shared = len(A & B) / max(len(A), len(B))
                if shared >= min_shared:
                    union(i, j)
    clusters: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        clusters.setdefault(r, []).append(i)
    return list(clusters.values())

# ------------------- CLI -------------------
@click.group()
@click.option("--base-dir", type=click.Path(file_okay=False, resolve_path=True),
              help="Base directory for input/output files (defaults to current working directory).")
@click.pass_context
def cli(ctx, base_dir):
    """Comment preprocessing CLI with base-dir and interactive whitelist support."""
    ctx.ensure_object(dict)
    ctx.obj["BASE_DIR"] = Path(base_dir) if base_dir else Path.cwd()

@cli.command()
@click.argument("input_csv", type=click.Path(exists=False, dir_okay=False))
@click.option("--out-dir", type=click.Path(file_okay=False), default="out", show_default=True)
@click.option("--id-col", default="comment_id", show_default=True, help="Column name for unique comment id.")
@click.option("--text-col", default="raw_text", show_default=True, help="Column name for raw comment text.")
@click.option("--whitelist", type=click.Path(exists=False, dir_okay=False), help="JSON list or dict of entity strings to keep.")
@click.option("--whitelist-types", default="name", show_default=True,
              help="Comma-separated types that honor whitelist: subset of name,address,zip,url,phone,email")
@click.option("--spacy-model", default="en_core_web_sm", show_default=True, help="spaCy model for name redaction.")
@click.option("--keep-urls/--redact-urls", default=False, show_default=True,
              help="Keep URLs in text (still redacts emails that appear inside URLs).")
@click.option("--redact-types", default="email,phone,url,address,zip,name", show_default=True,
              help="Comma-separated set of categories to redact. Overrides defaults. Options: email,phone,url,address,zip,name")
@click.option("--keep-names/--redact-names", default=False, show_default=True, help="Do not redact names.")
@click.option("--keep-emails/--redact-emails", default=False, show_default=True, help="Do not redact emails.")
@click.option("--keep-phones/--redact-phones", default=False, show_default=True, help="Do not redact phones.")
@click.option("--keep-addresses/--redact-addresses", default=False, show_default=True, help="Do not redact addresses (street/PO box).")
@click.option("--keep-zips/--redact-zips", default=False, show_default=True, help="Do not redact zip codes.")
@click.option("--extra-cols", default="", show_default=True,
              help="Comma-separated list of extra source columns to carry forward into cleaned_comments.csv")
@click.pass_context
def clean(ctx, input_csv, out_dir, id_col, text_col, whitelist, spacy_model, whitelist_types,
          keep_urls, redact_types, keep_names, keep_emails, keep_phones, keep_addresses, keep_zips, extra_cols):
    """
    Redact PII and write cleaned_comments.csv with: id, raw_text, redacted_text, pii_hits, normalized_text
    """
    base = ctx.obj["BASE_DIR"]

    input_path = resolve_path(base, input_csv, must_exist=True, description="input CSV")
    outp = resolve_path(base, out_dir, must_exist=False, description="output directory")
    outp.mkdir(parents=True, exist_ok=True)
    out_file = outp / "cleaned_comments.csv"

    wl_path = resolve_path(base, whitelist, must_exist=False, description="whitelist file") if whitelist else None
    if wl_path:
        wl = load_whitelist(wl_path)
    else:
        click.echo("[warn] No whitelist provided — proceeding with empty whitelist.")
        wl = {k: set() for k in ALL_REDACT_TYPES}

    rt = {t.strip() for t in redact_types.split(",") if t.strip()}
    invalid = rt - ALL_REDACT_TYPES
    if invalid:
        raise click.ClickException(f"Invalid --redact-types: {', '.join(sorted(invalid))}")
    active = set(rt) if rt else set(ALL_REDACT_TYPES)

    if keep_names:     active.discard("name")
    if keep_emails:    active.discard("email")
    if keep_phones:    active.discard("phone")
    if keep_addresses: active.discard("address")
    if keep_zips:      active.discard("zip")
    if keep_urls:      active.discard("url")

    enabled = {t.strip() for t in whitelist_types.split(",") if t.strip()}

    click.echo(f"[info] Redaction types active: {', '.join(sorted(active))}")
    click.echo(f"[info] Output file will be written to: {out_file}")

    df = pd.read_csv(input_path, dtype={id_col: str})
    if id_col not in df.columns or text_col not in df.columns:
        raise click.ClickException(f"Input must have columns '{id_col}' and '{text_col}'")
    
    extras = [c.strip() for c in extra_cols.split(",") if c.strip()]
    for c in extras:
        if c not in df.columns:
            raise click.ClickException(f"Extra column '{c}' not found in input CSV")

    redacted, hits, normalized = [], [], []
    for t in df[text_col].fillna(""):
        red_t, h = redact_text(
            t,
            wl,
            enabled,
            spacy_model,
            keep_urls=keep_urls,
            active_types=active
        )
        redacted.append(red_t)
        hits.append(json.dumps(h, ensure_ascii=False))
        normalized.append(normalize_for_dedupe(red_t))

    out = pd.DataFrame({
        "comment_id": df[id_col].astype(str),
        "raw_text": df[text_col].fillna(""),
        "redacted_text": redacted,
        "pii_hits": hits,
        "normalized_text": normalized,
    })

    for c in extras:
        out[c] = df[c]

    out.to_csv(out_file, index=False)
    click.echo(f"[ok] Wrote cleaned comments to {out_file}")

@cli.command()
@click.option("--cleaned", type=click.Path(exists=False, dir_okay=False),
              default="out/cleaned_comments.csv", show_default=True)
@click.option("--unique/--all", default=True)
@click.option("--whitelist", type=click.Path(dir_okay=False), default="whitelist.json")
@click.option("--interactive/--no-interactive", default=True, show_default=True,
              help="Open a checkbox menu to add selected values to whitelist.")
@click.pass_context
def list_redacted(ctx, cleaned, unique, whitelist, interactive):
    base = ctx.obj["BASE_DIR"]

    cleaned_path = resolve_path(base, cleaned, must_exist=True, description="cleaned file")
    wl_path = resolve_path(base, whitelist, must_exist=False, description="whitelist file")

    df = pd.read_csv(cleaned_path)
    from collections import defaultdict
    values = defaultdict(set if unique else list)

    for _, row in df.iterrows():
        try:
            hits = json.loads(row["pii_hits"])
        except Exception:
            continue
        for hit in hits:
            if unique:
                values[hit["type"]].add(hit["value"])
            else:
                values[hit["type"]].append(hit["value"])

    wl = load_whitelist(wl_path)

    for t in sorted(values.keys()):
        sorted_vals = sorted(values[t])
        click.echo(f"\n== {t.upper()} ==")
        if not sorted_vals:
            continue

        if interactive:
            selected = questionary.checkbox(
                f"Select {t.upper()} values to add to whitelist (space=toggle, enter=confirm)",
                choices=sorted_vals
            ).ask()
            if selected:
                for val in selected:
                    wl[t].add(val)
                click.echo(f"  [✓] Added {len(selected)} {t}(s) to whitelist")
        else:
            for v in sorted_vals:
                click.echo(v)

    wl_path.write_text(json.dumps({k: sorted(v) for k, v in wl.items()}, indent=2), encoding="utf-8")
    click.echo(f"[ok] Updated whitelist written to {wl_path}")

@cli.command(name="normalize-names")
@click.option("--cleaned", type=click.Path(exists=False, dir_okay=False),
              default="out/cleaned_comments.csv", show_default=True)
@click.option("--out-dir", type=click.Path(file_okay=False),
              default="out", show_default=True)
@click.option("--from-col", default="from", show_default=True,
              help="Column to use as the 'From' field for name normalization.")
@click.option("--text-col", default="redacted_text", show_default=True,
              help="Column containing comment text where names should be normalized.")
@click.option("--extra-cols", default="", show_default=True,
              help="Comma-separated list of extra columns to preserve in output.")
@click.option("--auto/--interactive", default=False, show_default=True,
              help="If set to --auto, apply convert_name() to all candidates without review.")
@click.option("--whitelist", default="whitelist.json", show_default=True,
              help="Whitelist file (names in this list will be ignored).")
@click.pass_context
def normalize_names(ctx, cleaned, out_dir, from_col, text_col, extra_cols,auto, whitelist):
    """
    Normalize names in the 'from' column and comment text.
    Uses whitelist.json to skip names and saves approved conversions in name_conversion_map.json.
    """
    base = ctx.obj["BASE_DIR"]

    cleaned_path = resolve_path(base, cleaned, must_exist=True, description="cleaned file")
    outp = resolve_path(base, out_dir, must_exist=False, description="output directory")
    outp.mkdir(parents=True, exist_ok=True)
    out_file = outp / "normalized_comments.csv"
    map_file = outp / "name_conversion_map.json"

    df = pd.read_csv(cleaned_path, dtype=str)

    if from_col not in df.columns or text_col not in df.columns:
        raise click.ClickException(f"Missing required columns '{from_col}' or '{text_col}'")

    extras = [c.strip() for c in extra_cols.split(",") if c.strip()]
    for c in extras:
        if c not in df.columns:
            raise click.ClickException(f"Extra column '{c}' not found in input CSV")

    # Load whitelist
    wl_path = resolve_path(base, whitelist, must_exist=False, description="whitelist file")
    wl = load_whitelist(wl_path) if wl_path and wl_path.exists() else {k: set() for k in ALL_REDACT_TYPES}
    wl_names = wl.get("name", set())

    # Load existing conversion map
    if map_file.exists():
        existing_map = json.loads(map_file.read_text(encoding="utf-8"))
        click.echo(f"[info] Loaded existing name conversion map with {len(existing_map)} entries")
    else:
        existing_map = {}

    # Collect unique names
    candidates = set()
    nlp = get_nlp("en_core_web_sm")

    for val in df[from_col].dropna().unique():
        if val.strip() and val.strip() not in wl_names:
            candidates.add(val.strip())

    for text in df[text_col].dropna():
        doc = nlp(str(text))
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                name = ent.text.strip()
                if name and name not in wl_names:
                    candidates.add(name)

    # Interactive review only for new names
    # mapping = dict(existing_map)

    if auto:
        click.echo("[info] Running in auto mode — applying default conversions without review")
        for name in sorted(candidates):
            if name not in mapping:
                mapping[name] = convert_name(name)
    else:
        mapping = review_names(candidates, existing_map)

    # for name in sorted(candidates):
    #     if name in mapping:  # already decided
    #         continue
    #     suggested = convert_name(name)
    #     click.echo(f"\nName: {name} → {suggested}")
    #     ans = questionary.confirm("Apply this conversion?").ask()
    #     mapping[name] = suggested if ans else name

    # Save updated map
    map_file.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    click.echo(f"[ok] Saved name conversion map to {map_file}")

    # Apply mapping to dataframe
    records = []
    for _, row in df.iterrows():
        f = str(row[from_col]) if pd.notna(row[from_col]) else ""
        t = str(row[text_col]) if pd.notna(row[text_col]) else ""

        new_from = mapping.get(f, f)
        new_text = t
        for orig, conv in mapping.items():
            if orig not in wl_names and orig != conv:
                new_text = new_text.replace(orig, conv)

        out_row = {
            "comment_id": row.get("comment_id"),
            from_col: new_from,
            text_col: new_text
        }
        for c in extras:
            out_row[c] = row[c]
        records.append(out_row)

    pd.DataFrame(records).to_csv(out_file, index=False)
    click.echo(f"[ok] Wrote normalized comments to {out_file}")

@cli.command()
@click.option("--cleaned", type=click.Path(exists=False, dir_okay=False), default="out/cleaned_comments.csv", show_default=True)
@click.option("--out-dir", type=click.Path(file_okay=False), default="out", show_default=True)
@click.option("--high-thresh", type=float, default=0.95, show_default=True)
@click.option("--med-thresh", type=float, default=0.85, show_default=True)
@click.option("--min-shared-frac", type=float, default=0.80, show_default=True)
def group(ctx, cleaned, out_dir, high_thresh, med_thresh, min_shared_frac):
    """
    Build near-duplicate groups from cleaned_comments.csv and write grouping_members.json
    """
    base = ctx.obj["BASE_DIR"]

    input_path = resolve_path(base, cleaned, must_exist=True, description="input CSV")
    outp = resolve_path(base, out_dir, must_exist=False, description="output directory")
    outp.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"comment_id": str})
    texts = df["normalized_text"].fillna("").tolist()
    groups = build_groups(texts, high_thresh, med_thresh, min_shared_frac)

    # representative = earliest by comment_id (or add a date col if available)
    records = []
    for gid, members in enumerate(groups, start=1):
        rep_idx = sorted(members, key=lambda i: df.loc[i, "comment_id"])[0]
        records.append({
            "group_id": f"G-{gid:06d}",
            "representative_comment_id": df.loc[rep_idx, "comment_id"],
            "member_comment_ids": [df.loc[i, "comment_id"] for i in members],
        })
    path = outp / "grouping_members.json"
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    click.echo(f"[ok] Wrote {path} ({len(records)} groups)")

@cli.command(name="review-export")
@click.option("--cleaned", type=click.Path(exists=True, dir_okay=False), default="out/cleaned_comments.csv", show_default=True)
@click.option("--groups-json", type=click.Path(exists=True, dir_okay=False), default="out/grouping_members.json", show_default=True)
@click.option("--out-dir", type=click.Path(file_okay=False), default="out", show_default=True)
@click.option("--preview-members", type=int, default=10, show_default=True, help="How many member ids to preview per group.")
def review_export(ctx, cleaned, groups_json, out_dir, preview_members):
    """
    Create analyst sheet dedupe_review.csv with representative text + preview of members and a 'merge?' column.
    """
    base = ctx.obj["BASE_DIR"]

    input_path = resolve_path(base, cleaned, must_exist=True, description="input CSV")
    outp = resolve_path(base, out_dir, must_exist=False, description="output directory")
    group_path = resolve_path(base, groups_json, must_exist=True, description="group member JSON")
    outp.mkdir(parents=True, exist_ok=True)


    df = pd.read_csv(input_path, dtype={"comment_id": str})
    idx = df.set_index("comment_id")

    groups = json.loads(Path(group_path).read_text(encoding="utf-8"))
    rows = []
    for g in groups:
        rep_id = g["representative_comment_id"]
        rep_text = idx.loc[rep_id, "redacted_text"] if rep_id in idx.index else ""
        members = g["member_comment_ids"][:preview_members]
        rows.append({
            "group_id": g["group_id"],
            "representative_comment_id": rep_id,
            "representative_text": rep_text,
            "member_ids_preview": ";".join(members),
            "num_members": len(g["member_comment_ids"]),
            "merge?": ""  # analyst fills yes/no/split
        })
    out = pd.DataFrame(rows)
    out_file = outp / "dedupe_review.csv"
    out.to_csv(out_file, index=False)
    click.echo(f"[ok] Wrote {out_file}")

@cli.command()
@click.option("--cleaned", type=click.Path(exists=False, dir_okay=False), default="out/cleaned_comments.csv", show_default=True)
@click.option("--groups-json", type=click.Path(exists=False, dir_okay=False), default="out/grouping_members.json", show_default=True)
@click.option("--review-csv", type=click.Path(exists=False, dir_okay=False), default="out/dedupe_review.csv", show_default=True)
@click.option("--out-dir", type=click.Path(file_okay=False), default="out", show_default=True)
def finalize(ctx, cleaned, groups_json, review_csv, out_dir):
    """
    Build final tables after analyst marks 'merge?' in dedupe_review.csv.
    Writes comment_groups.csv and canonical_comments.csv.
    """
    base = ctx.obj["BASE_DIR"]

    input_path = resolve_path(base, cleaned, must_exist=True, description="input CSV")
    group_path = resolve_path(base, groups_json, must_exist=True, description="group member JSON")
    review_path = resolve_path(base, review_csv, must_exist=True, description="group review CSV")

    outp = resolve_path(base, out_dir, must_exist=False, description="output directory")
    outp.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"comment_id": str}).set_index("comment_id")
    groups = json.loads(Path(group_path).read_text(encoding="utf-8"))
    review = pd.read_csv(review_path, dtype={"representative_comment_id": str})
    decision = {r["group_id"]: str(r.get("merge?", "")).strip().lower() for _, r in review.iterrows()}

    kept = [g for g in groups if decision.get(g["group_id"], "") == "yes"]
    if not kept:
        click.echo("[warn] No groups approved (merge? == 'yes'). Nothing to write.", err=True)

    # comment_groups.csv
    rows_cg = []
    for g in kept:
        rep_id = g["representative_comment_id"]
        for cid in g["member_comment_ids"]:
            rows_cg.append({
                "group_id": g["group_id"],
                "comment_id": cid,
                "is_representative": cid == rep_id
            })
    pd.DataFrame(rows_cg).to_csv(outp / "comment_groups.csv", index=False)

    # canonical_comments.csv
    rows_cc = []
    for g in kept:
        rep_id = g["representative_comment_id"]
        canon_text = df.loc[rep_id, "redacted_text"] if rep_id in df.index else ""
        rows_cc.append({
            "group_id": g["group_id"],
            "representative_comment_id": rep_id,
            "canonical_text": canon_text
        })
    pd.DataFrame(rows_cc).to_csv(outp / "canonical_comments.csv", index=False)
    click.echo(f"[ok] Wrote {outp/'comment_groups.csv'} and {outp/'canonical_comments.csv'}")

if __name__ == "__main__":
    cli()
