from complaint_intel.approaches.hybrid import HybridClassifier, tune_threshold
from complaint_intel.approaches.llm_client import LLMClient, parse_label
from complaint_intel.approaches.prompting import FewShotLLM, ZeroShotLLM
from complaint_intel.approaches.rag import Embedder, RAGClassifier, VectorIndex
from complaint_intel.approaches.tfidf import TfidfClassifier
from complaint_intel.demo_data import demo_frame
from complaint_intel.training.extraction_schema import field_scores, parse

LABELS = ["Credit card", "Mortgage", "Other"]


def _data():
    df = demo_frame()
    return df["narrative"].tolist(), df["label"].tolist()


def _client(tmp_path):
    return LLMClient({"provider": "dummy", "model": "dummy", "cache_dir": str(tmp_path)})


def test_parse_label_exact_and_fuzzy():
    assert parse_label('{"label": "credit card", "confidence": 0.9}', LABELS) == ("Credit card", 0.9)
    label, conf = parse_label('{"label": "Credit cards", "confidence": 0.9}', LABELS)
    assert label == "Credit card" and conf < 0.9
    assert parse_label("no idea", LABELS) == ("Other", 0.0)


def test_tfidf_learns_demo_data():
    texts, labels = _data()
    clf = TfidfClassifier(max_features=5000).fit(texts, labels)
    preds = clf.predict(texts)
    assert sum(p.label == l for p, l in zip(preds, labels)) / len(labels) > 0.8


def test_prompting_and_rag_run_offline(tmp_path):
    texts, labels = _data()
    client = _client(tmp_path)
    for clf in (ZeroShotLLM(client), FewShotLLM(client)):
        preds = clf.fit(texts, labels).predict(texts[:3])
        assert all(p.label in set(labels) for p in preds)
    rag = RAGClassifier(client, VectorIndex(Embedder(offline=True)), k=3).fit(texts, labels)
    p = rag.predict([texts[0]])[0]
    assert len(p.evidence) == 3 and p.evidence[0]["similarity"] >= p.evidence[-1]["similarity"]


def test_hybrid_escalates_only_low_confidence(tmp_path):
    texts, labels = _data()
    ft = TfidfClassifier(max_features=5000).fit(texts, labels)
    rag = RAGClassifier(_client(tmp_path), VectorIndex(Embedder(offline=True)), k=3).fit(texts, labels)
    hy = HybridClassifier(ft, rag, threshold=1.01)          # everything below threshold -> all escalated
    hy.predict(texts[:4])
    assert hy.last_escalation_rate == 1.0
    hy = HybridClassifier(ft, rag, threshold=0.0)           # nothing escalated
    preds = hy.predict(texts[:4])
    assert hy.last_escalation_rate == 0.0 and all(p.evidence for p in preds)


def test_tune_threshold():
    assert tune_threshold([0.9, 0.8, 0.7, 0.6], [1, 1, 1, 0], 0.95) == 0.7


def test_extraction_schema_parse_and_score():
    text = '{"amount_disputed": "$1,200.50", "incident_date": "2026-02-01", "requested_remedy": "refund", ' \
           '"regulations_cited": ["FCRA", "NOT_A_LAW"], "urgency": "high", "summary": "Double charge."}'
    facts = parse(text)
    assert facts["amount_disputed"] == 1200.5 and facts["regulations_cited"] == ["FCRA"]
    s = field_scores(facts, facts)
    assert s["amount"] == s["date"] == s["remedy"] == 1 and s["regulations_f1"] == 1.0
    assert field_scores(None, facts)["valid_json"] == 0
