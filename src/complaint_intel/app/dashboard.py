"""Streamlit dashboard: benchmark results + live triage of a pasted complaint.

    streamlit run src/complaint_intel/app/dashboard.py
    COMPLAINT_INTEL_DEMO=1 streamlit run src/complaint_intel/app/dashboard.py     # no data/models needed
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from complaint_intel.config import load_config, resolve

st.set_page_config(page_title="complaint-intel", layout="wide")
cfg = load_config()
results_dir = resolve(cfg.evaluation.results_dir)

st.title("complaint-intel")
st.caption("Fine-tuning vs RAG vs prompting for triaging real CFPB consumer complaints")

tab_bench, tab_live, tab_curve = st.tabs(["Benchmark", "Triage a complaint", "Learning curve"])

with tab_bench:
    path = results_dir / "benchmark.json"
    if path.exists():
        df = pd.DataFrame(json.loads(path.read_text())).T
        show = ["accuracy", "macro_f1", "rare_class_macro_f1", "ece", "coverage_at_target_precision",
                "p95_ms", "llm_cost_per_1k_usd", "cites_precedents"]
        st.dataframe(df[[c for c in show if c in df.columns]], use_container_width=True)
        metric = st.selectbox("Compare on", [c for c in show[:5] if c in df.columns])
        st.bar_chart(df[metric].astype(float))
    else:
        st.info("No benchmark yet. Run `python -m complaint_intel.evaluation.run_benchmark`.")

with tab_live:
    text = st.text_area("Paste a complaint", height=180,
                        placeholder="e.g. My bank charged three overdraft fees in one day and won't refund them...")
    company = st.text_input("Company (optional)", "unknown")
    if st.button("Run multi-agent triage", type="primary") and text.strip():
        from complaint_intel.agents.orchestrator import make_clients, run_workflow

        with st.spinner("Intake → risk + precedent → response ..."):
            out = run_workflow(text, make_clients(local=True), company)
        c1, c2, c3 = st.columns(3)
        c1.metric("Category", out["triage"]["label"], f"{out['triage']['confidence']:.0%} confidence")
        c2.metric("Priority", out["risk"]["priority"], f"P(relief) {out['risk']['p_monetary_relief']:.0%}")
        c3.metric("Routing", out["triage"]["route"])
        st.subheader("Draft reply (needs analyst approval)")
        st.write(out["draft_response"].get("draft", ""))
        st.subheader("Similar past cases")
        st.dataframe(pd.DataFrame(out["precedent"]["cases"]), use_container_width=True)
        with st.expander("Agent trace (A2A)"):
            st.json(out["trace"])

with tab_curve:
    path = results_dir / "learning_curve.json"
    if path.exists():
        lc = pd.DataFrame(json.loads(path.read_text()))
        lc["n_train"] = lc["n_train"].astype(str)
        st.line_chart(lc.set_index("n_train")[["accuracy", "macro_f1"]])
        st.caption("Compare with the RAG row on the Benchmark tab: where the lines cross is the label budget "
                   "at which fine-tuning starts to pay off.")
    else:
        st.info("No learning curve yet. Run `python -m complaint_intel.training.learning_curve`.")
