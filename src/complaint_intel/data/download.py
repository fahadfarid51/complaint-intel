"""Download the CFPB complaint data.

    python -m complaint_intel.data.download            # source set in configs/default.yaml
    python -m complaint_intel.data.download --all      # archive source: every export (several GB)

Two sources of the same CFPB data:
  hf      : a Parquet conversion of the CFPB bulk export on the Hugging Face Hub (default; works from Colab)
  archive : the CFPB's own narratives archive zips (files.consumerfinance.gov). The CFPB server refuses
            scripted downloads from some cloud hosts; if so, download the zips in a browser into data/raw/.

Files are skipped if already present, so the command is safe to re-run.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from complaint_intel.config import load_config, resolve

ALL_ARCHIVE_FILES = [
    "CCDB_Export_21_August_2026.zip",
    "CCDB_Export_20_July_2026.zip",
    "CCDB_Export_19_June_2026.zip",
    "CCDB_Export_18_May_2026.zip",
    "CCDB_Export_17_April_2026.zip",
    "CCDB_Export_16_March_2026.zip",
    "CCDB_Export_15_January_2026_through_February_2026.zip",
    "CCDB_Export_14_November_2025_through_December_2025.zip",
    "CCDB_Export_13_September_2025_through_October_2025.zip",
    "CCDB_Export_12_July_2025_through_August_2025.zip",
    "CCDB_Export_11_May_2025_through_June_2025.zip",
    "CCDB_Export_10_March_2025_through_April_2025.zip",
    "CCDB_Export_9_January_2025_through_February_2025.zip",
    "CCDB_Export_8_November_2024_through_December_2024.zip",
    "CCDB_Export_7_August_2024_through_October_2024.zip",
    "CCDB_Export_6_April_2024_through_July_2024.zip",
    "CCDB_Export_5_September_2023_through_March_2024.zip",
    "CCDB_Export_4_November_2022_through_August_2023.zip",
    "CCDB_Export_3_May_2021_through_October_2022.zip",
    "CCDB_Export_2_May_2018_through_April_2021.zip",
    "CCDB_Export_1_December_2011_through_April_2018.zip",
]


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip  {dest.name} (already downloaded)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"get   {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "complaint-intel research project"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def download_hf(repo_id: str, dest: Path) -> None:
    """Fetch a Parquet mirror of the CFPB database from the Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest),
                             allow_patterns=["*.parquet", "**/*.parquet", "README.md"])
    files = sorted(Path(path).rglob("*.parquet"))
    print(f"downloaded {len(files)} parquet files ({sum(f.stat().st_size for f in files) / 1e9:.2f} GB) -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--all", action="store_true", help="download every archive export")
    args = ap.parse_args()
    cfg = load_config(args.config)

    raw_dir = resolve(cfg.data.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if cfg.data.get("source", "archive") == "hf":
        download_hf(cfg.data.hf_dataset, raw_dir / "hf")
        return
    files = ALL_ARCHIVE_FILES if args.all else cfg.data.archive_files
    for name in files:
        download(cfg.data.archive_base_url + name, raw_dir / name)


if __name__ == "__main__":
    main()
