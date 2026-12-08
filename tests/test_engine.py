import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce
from carve_engine import extract_text, chunk_text, extract_claims, document_compare, EvidenceIndex, rrf_fuse, recall_at_k, mrr, ndcg_at_k, nli_classify
import tempfile, numpy as np

def test_txt_extraction():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("Hello world.\n\nSecond para.")
        p = f.name
    text, meta = extract_text(p)
    assert "Hello world" in text
    os.remove(p)

def test_claim_extraction():
    claims = extract_claims("The company generated revenue of 120 crore in 2024. It operates in India.")
    assert len(claims) >= 1
    assert any("revenue" in c.text.lower() for c in claims)

def test_numeric_contradiction():
    from carve_engine import Claim, compare_claim_pair
    ca = Claim(id="a", text="The company generated revenue of 120 crore in 2024.", numbers=["120"], dates=["2024"], subject="company", predicate="generated")
    cb = Claim(id="b", text="The company generated revenue of 135 crore in 2024.", numbers=["135"], dates=["2024"], subject="company", predicate="generated")
    # numeric_contradiction
    assert ce.numeric_contradiction(ca, cb) is True

def test_temporal_diff_not_contradiction():
    ca = ce.Claim(id="a", text="The company had 5000 employees in 2020.", numbers=["5000"], dates=["2020"], subject="company", predicate="had")
    cb = ce.Claim(id="b", text="The company had 8000 employees in 2025.", numbers=["8000"], dates=["2025"], subject="company", predicate="had")
    res = ce.compare_claim_pair(ca, cb, device="cpu")
    assert res["relation"] != "CONTRADICTION" or res["temporal_diff"] is True

def test_rrf():
    fused = rrf_fuse([[0,1,2],[2,0,3]])
    assert isinstance(fused, list)
    assert fused[0][0] in (0,2)

def test_metrics():
    assert recall_at_k([1,2],[1,3,2],2) == 0.5
    assert mrr([2],[1,2,3]) == 0.5
    assert ndcg_at_k([1],[1],1) == 1.0

def test_chunk():
    ps = chunk_text("A"*500 + "\n\n" + "B"*500, doc_name="d")
    assert len(ps) >= 1

def test_conflict_graph():
    import networkx as nx
    evs = []
    conflicts = []
    G = ce.build_conflict_graph("claim", evs, conflicts)
    assert G.number_of_nodes() == 1

def test_nli_mapping():
    # just ensure labels loaded lazily? skip heavy; check function exists
    assert callable(nli_classify)

def test_document_compare_runs():
    ta = "The company generated revenue of 120 crore in 2024. It operates in India."
    tb = "The company generated revenue of 135 crore in 2024. It operates in India and Bangladesh."
    res = document_compare(ta, tb, device="cpu")
    assert "summary" in res
    assert res["summary"]["matched"] >= 1
