import numpy as np
import pandas as pd

from complaint_intel.risk.outcome_model import calibration_table, make_target, score_psi, usable


def test_target_and_open_cases():
    df = pd.DataFrame({"company_response": ["Closed with monetary relief", "Closed with explanation", "In progress", ""]})
    kept = usable(df)
    assert len(kept) == 2
    assert make_target(kept).tolist() == [1, 0]


def test_calibration_table_and_psi():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=2000)
    y = (rng.uniform(size=2000) < p).astype(int)
    table = calibration_table(y, p, bins=5)
    assert all(abs(r["mean_score"] - r["actual_rate"]) < 0.1 for r in table)
    assert score_psi(p, p) < 1e-3
    assert score_psi(p, p ** 4) > 0.25
