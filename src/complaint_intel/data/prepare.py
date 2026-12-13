"""Turn the raw CFPB archive into clean, split, model-ready tables.

    python -m complaint_intel.data.prepare

Steps
  1. Read every archive zip in data/raw (CSV inside; column names normalised to snake_case).
  2. Keep complaints with a usable narrative; trim whitespace; drop exact duplicate narratives.
  3. Build the label (product or issue). Rare classes -> "Other", decided on TRAIN counts only,
     so the test set never influences preprocessing.
  4. Temporal split on date_received: train < val_start <= val < test_start <= test.
  5. Save train/val/test plus a fixed, stratified benchmark sample of the test set.

Why temporal and not random: complaints drift (new products, new scams, taxonomy changes).
A random split leaks the future into training and overstates every approach equally badly.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

from complaint_intel.config import load_config, resolve

# CFPB header -> our name. Matching is done on a normalised form, so case/spacing/punctuation don't matter.
COLUMN_ALIASES = {
    "date_received": "date_received",
    "product": "product",
    "sub_product": "sub_product",
    "issue": "issue",
    "sub_issue": "sub_issue",
    "consumer_complaint_narrative": "narrative",
    "complaint_what_happened": "narrative",
    "company_public_response": "company_public_response",
    "company": "company",
    "state": "state",
    "zip_code": "zip_code",
    "tags": "tags",
    "consumer_consent_provided": "consent",
    "submitted_via": "submitted_via",
    "date_sent_to_company": "date_sent_to_company",
    "company_response_to_consumer": "company_response",
    "timely_response": "timely_response",
    "consumer_disputed": "consumer_disputed",
    "complaint_id": "complaint_id",
}

KEEP = [
    "complaint_id", "date_received", "product", "sub_product", "issue", "sub_issue",
    "narrative", "company", "state", "tags", "submitted_via", "company_response", "timely_response",
]


def to_naive_dates(s: pd.Series) -> pd.Series:
    """Parse dates and drop any timezone (sources differ: plain strings vs UTC-aware timestamps)."""
    return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_convert(None)


def normalise_name(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        key = normalise_name(col)
        if key in COLUMN_ALIASES:
            mapping[col] = COLUMN_ALIASES[key]
    return df.rename(columns=mapping)


def read_archive(path: Path) -> pd.DataFrame:
    """Read one archive zip. Handles one or more CSV/JSON files inside."""
    frames = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            lower = name.lower()
            with z.open(name) as f:
                if lower.endswith(".csv"):
                    frames.append(pd.read_csv(f, dtype=str, keep_default_na=False, low_memory=False))
                elif lower.endswith(".json"):
                    frames.append(pd.read_json(f, dtype=False))
    if not frames:
        raise ValueError(f"{path.name}: no CSV or JSON file found inside the zip")
    df = normalise_columns(pd.concat(frames, ignore_index=True))
    missing = {"date_received", "product", "issue", "narrative"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: expected columns not found: {sorted(missing)}; got {list(df.columns)}")
    df["source_file"] = path.name
    return df


def read_parquet_dir(path: Path, min_date: str | None = None, batch_rows: int = 250_000) -> pd.DataFrame:
    """Stream a directory of CFPB Parquet files, keeping only rows with a narrative (and after min_date).

    Streams row batches so 16M+ rows never sit in memory at once.
    """
    import pyarrow.parquet as pq

    files = sorted(Path(path).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {path}")
    min_ts = pd.Timestamp(min_date) if min_date else None
    wanted = set(COLUMN_ALIASES)
    frames = []
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in pf.schema_arrow.names if normalise_name(c) in wanted]
        for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
            df = normalise_columns(batch.to_pandas())
            if "narrative" not in df:
                raise ValueError(f"{f.name}: no narrative column; got {list(df.columns)}")
            df = df[df["narrative"].notna() & (df["narrative"].astype(str).str.len() > 0)]
            df["date_received"] = to_naive_dates(df["date_received"])
            if min_ts is not None:
                df = df[df["date_received"] >= min_ts]
            if len(df):
                other = [c for c in df.columns if c != "date_received"]
                df[other] = df[other].fillna("").astype(str)
                frames.append(df)
        print(f"read {f.name}: kept {sum(len(x) for x in frames):,} rows so far")
    out = pd.concat(frames, ignore_index=True)
    missing = {"date_received", "product", "issue", "narrative"} - set(out.columns)
    if missing:
        raise ValueError(f"expected columns not found: {sorted(missing)}")
    out["source_file"] = "hf"
    return out


def auto_split_dates(dates: pd.Series, test_months: int = 2, val_months: int = 2) -> tuple[str, str]:
    """Test = the last `test_months` complete-ish months, val = the `val_months` before that."""
    last = pd.Timestamp(dates.max()).to_period("M").to_timestamp()
    test_start = last - pd.DateOffset(months=test_months - 1)
    val_start = test_start - pd.DateOffset(months=val_months)
    return str(val_start.date()), str(test_start.date())


def clean(df: pd.DataFrame, min_chars: int, max_chars: int) -> pd.DataFrame:
    df = df[[c for c in KEEP if c in df.columns]].copy()
    df["narrative"] = (
        df["narrative"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df = df[df["narrative"].str.len() >= min_chars]
    df["narrative"] = df["narrative"].str.slice(0, max_chars)
    df["date_received"] = to_naive_dates(df["date_received"])
    df = df.dropna(subset=["date_received"])
    for col in ("product", "issue"):
        df[col] = df[col].astype(str).str.strip()
        df = df[df[col] != ""]
    if "complaint_id" in df.columns:
        df = df.drop_duplicates(subset="complaint_id")
    # The same text filed twice would otherwise sit in train and test at once.
    df = df.drop_duplicates(subset="narrative")
    return df.sort_values("date_received").reset_index(drop=True)


def temporal_split(df: pd.DataFrame, val_start: str, test_start: str):
    val_start, test_start = pd.Timestamp(val_start), pd.Timestamp(test_start)
    train = df[df["date_received"] < val_start]
    val = df[(df["date_received"] >= val_start) & (df["date_received"] < test_start)]
    test = df[df["date_received"] >= test_start]
    return train.copy(), val.copy(), test.copy()


def build_labels(train, val, test, field: str, min_count: int):
    counts = train[field].value_counts()
    keep = set(counts[counts >= min_count].index)
    for part in (train, val, test):
        part["label"] = part[field].where(part[field].isin(keep), "Other")
    labels = sorted(set(train["label"]))
    return labels, counts


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Proportional sample, but every class gets at least a few rows so rare-class metrics exist."""
    if len(df) <= n:
        return df.copy()
    min_per_class = 5
    parts = []
    for _, g in df.groupby("label"):
        k = max(min_per_class, round(n * len(g) / len(df)))
        parts.append(g.sample(n=min(k, len(g)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def save_table(df: pd.DataFrame, path_no_ext: Path) -> Path:
    try:
        out = path_no_ext.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    except ImportError:
        out = path_no_ext.with_suffix(".csv.gz")
        df.to_csv(out, index=False)
    return out


def load_table(path_no_ext: Path) -> pd.DataFrame:
    for suffix, reader in ((".parquet", pd.read_parquet), (".csv.gz", pd.read_csv)):
        p = path_no_ext.with_suffix(suffix)
        if p.exists():
            df = reader(p)
            df["date_received"] = to_naive_dates(df["date_received"])
            return df
    raise FileNotFoundError(f"{path_no_ext}.parquet / .csv.gz not found; run `python -m complaint_intel.data.prepare`")


def load_split(name: str, cfg=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    return load_table(resolve(cfg.data.processed_dir) / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg.data

    raw_dir, out_dir = resolve(d.raw_dir), resolve(d.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if d.get("source", "archive") == "hf":
        raw = read_parquet_dir(raw_dir / "hf", d.get("min_date"))
        sources = [d.hf_dataset]
    else:
        zips = sorted(raw_dir.glob("*.zip"))
        if not zips:
            raise SystemExit(f"No archive zips in {raw_dir}. Run `python -m complaint_intel.data.download` first.")
        raw = pd.concat([read_archive(z) for z in zips], ignore_index=True)
        sources = [z.name for z in zips]
    print(f"raw rows with narrative: {len(raw):,}")
    df = clean(raw, d.min_narrative_chars, d.max_narrative_chars)
    del raw
    print(f"rows after cleaning and de-duplication: {len(df):,}")

    val_start, test_start = d.val_start, d.test_start
    if val_start == "auto" or test_start == "auto":
        val_start, test_start = auto_split_dates(df["date_received"])
    print(f"temporal split: val from {val_start}, test from {test_start}")
    train, val, test = temporal_split(df, val_start, test_start)
    labels, counts = build_labels(train, val, test, d.label_field, d.min_class_count)
    bench = stratified_sample(test, d.benchmark_sample_size, d.seed)

    for name, part in [("train", train), ("val", val), ("test", test), ("benchmark", bench)]:
        path = save_table(part, out_dir / name)
        print(f"{name:<10} {len(part):>9,} rows  -> {path.name}")

    meta = {
        "label_field": d.label_field,
        "labels": labels,
        "n_labels": len(labels),
        "rows": {"train": len(train), "val": len(val), "test": len(test), "benchmark": len(bench)},
        "date_ranges": {
            name: [str(p["date_received"].min().date()), str(p["date_received"].max().date())]
            for name, p in [("train", train), ("val", val), ("test", test)] if len(p)
        },
        "train_class_counts": {k: int(v) for k, v in counts.items()},
        "source": sources,
        "split_dates": {"val_start": val_start, "test_start": test_start},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(labels)} labels; metadata -> {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
