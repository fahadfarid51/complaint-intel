import io
import zipfile

import pandas as pd

from complaint_intel.data.prepare import (build_labels, clean, normalise_columns, read_archive, stratified_sample,
                                          temporal_split)

CFPB_HEADER = ["Date received", "Product", "Sub-product", "Issue", "Sub-issue", "Consumer complaint narrative",
               "Company public response", "Company", "State", "ZIP code", "Tags", "Consumer consent provided?",
               "Submitted via", "Date sent to company", "Company response to consumer", "Timely response?",
               "Consumer disputed?", "Complaint ID"]


def _frame(n=30):
    rows = []
    for i in range(n):
        rows.append({
            "date_received": pd.Timestamp("2025-10-01") + pd.Timedelta(days=10 * i),
            "product": "Credit card" if i % 3 else "Mortgage", "issue": "Fees",
            "narrative": f"complaint number {i} " + "x" * 60, "complaint_id": str(i), "company": "Demo",
        })
    return pd.DataFrame(rows)


def test_normalise_cfpb_headers():
    df = normalise_columns(pd.DataFrame(columns=CFPB_HEADER))
    for col in ("date_received", "narrative", "company_response", "complaint_id", "timely_response"):
        assert col in df.columns


def test_read_archive_from_zip(tmp_path):
    csv = ",".join(f'"{h}"' for h in CFPB_HEADER) + "\n" + \
        "2026-01-05,Credit card,,Fees,,My card charged a fee twice for the same month and will not refund,,Demo,NY,,,Consent provided,Web,2026-01-05,Closed with monetary relief,Yes,N/A,1\n"
    path = tmp_path / "CCDB_Export_test.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("complaints.csv", csv)
    df = read_archive(path)
    assert df.loc[0, "narrative"].startswith("My card")
    assert df.loc[0, "company_response"] == "Closed with monetary relief"


def test_clean_drops_short_and_duplicate():
    df = _frame(5)
    df.loc[1, "narrative"] = "too short"
    df.loc[2, "narrative"] = df.loc[3, "narrative"]
    out = clean(df, min_chars=50, max_chars=4000)
    assert len(out) == 3


def test_temporal_split_has_no_overlap():
    train, val, test = temporal_split(_frame(), "2026-03-01", "2026-06-01")
    assert train["date_received"].max() < val["date_received"].min()
    assert val["date_received"].max() < test["date_received"].min()


def test_rare_labels_decided_on_train_only():
    train, val, test = temporal_split(_frame(), "2026-03-01", "2026-06-01")
    labels, _ = build_labels(train, val, test, "product", min_count=6)
    assert "Other" in set(train["label"]) or len(labels) == 2
    assert set(test["label"]) <= set(labels) | {"Other"}


def test_stratified_sample_keeps_every_class():
    df = _frame(300)
    df["label"] = df["product"]
    s = stratified_sample(df, 20, seed=0)
    assert set(s["label"]) == set(df["label"])


def test_auto_split_dates_uses_latest_months():
    from complaint_intel.data.prepare import auto_split_dates

    dates = pd.Series(pd.date_range("2024-01-01", "2026-01-20", freq="D"))
    val_start, test_start = auto_split_dates(dates)
    assert (val_start, test_start) == ("2025-10-01", "2025-12-01")


def test_read_parquet_dir_filters_and_normalises(tmp_path):
    import pytest

    pytest.importorskip("pyarrow")
    from complaint_intel.data.prepare import read_parquet_dir

    df = pd.DataFrame({
        "date_received": pd.to_datetime(["2023-05-01", "2025-02-01", "2025-03-01"]).tz_localize("UTC"),
        "product": ["Credit card"] * 3, "issue": ["Fees"] * 3,
        "consumer_complaint_narrative": ["old one " * 10, None, "kept narrative " * 10],
        "company_response_to_consumer": ["Closed with explanation", None, None],
        "complaint_id": ["1", "2", "3"],
    })
    (tmp_path / "hf").mkdir()
    df.to_parquet(tmp_path / "hf" / "part-0.parquet")
    out = read_parquet_dir(tmp_path / "hf", min_date="2024-01-01")
    assert len(out) == 1 and out.iloc[0]["narrative"].startswith("kept")
    assert out.iloc[0]["company_response"] == ""


def test_to_naive_dates_handles_strings_and_utc():
    from complaint_intel.data.prepare import to_naive_dates

    a = to_naive_dates(pd.Series(["2025-01-02", "bad"]))
    b = to_naive_dates(pd.Series(pd.to_datetime(["2025-01-02"]).tz_localize("UTC")))
    assert a.iloc[0] == b.iloc[0] == pd.Timestamp("2025-01-02") and pd.isna(a.iloc[1])
