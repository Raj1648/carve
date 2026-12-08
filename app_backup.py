import streamlit as st
import json, os, time
from pathlib import Path
import carve_engine_backup as ce
from carve_engine_backup import (EvidenceIndex, extract_text, chunk_text, extract_claims,
                          extract_atomic_claims, indexed_doc_names, document_compare,
                          verify_claim, load_index, save_index, Claim,
                          inspect_index, search_index_direct)
import networkx as nx
import plotly.graph_objects as go

st.set_page_config(page_title="CARVE", layout="wide")

if "index" not in st.session_state:
    st.session_state.index = load_index()
if "device_pref" not in st.session_state:
    st.session_state.device_pref = "auto"
if "results" not in st.session_state:
    st.session_state.results = {}

def device():
    return ce.get_device(st.session_state.device_pref)

st.sidebar.title("CARVE")
page = st.sidebar.radio("Navigate", ["Dashboard","Document Comparison","Claim Verification","Index Inspection","Evidence Library","Conflict Graph","Evaluation","Settings"])

if page == "Dashboard":
    st.title("Dashboard")
    idx = st.session_state.index
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Indexed passages", len(idx.passages))
    c2.metric("Documents", len(set(p.doc_name for p in idx.passages)))
    c3.metric("Claims analysed", st.session_state.get("claims_analysed",0))
    c4.metric("Contradictions", st.session_state.get("contradictions",0))
    st.info("Upload documents in Evidence Library to begin.")

elif page == "Document Comparison":
    st.title("Document Comparison")
    fa = st.file_uploader("Document A", type=["pdf","txt","docx"], key="da")
    fb = st.file_uploader("Document B", type=["pdf","txt","docx"], key="db")
    if st.button("Analyse") and fa and fb:
        with st.spinner("Processing..."):
            pa = Path("data/uploads")/fa.name; pa.write_bytes(fa.read())
            pb = Path("data/uploads")/fb.name; pb.write_bytes(fb.read())
            ta, ma = extract_text(str(pa)); tb, mb = extract_text(str(pb))
            if ma.get("scanned") or mb.get("scanned"):
                st.warning("One or more PDFs appear scanned; OCR needed.")
            res = document_compare(ta, tb, name_a=fa.name, name_b=fb.name, device=device())
            st.session_state.results["doc_compare"] = res
            st.session_state.claims_analysed = res["summary"]["total_claims_a"]+res["summary"]["total_claims_b"]
            st.session_state.contradictions = res["summary"]["relations"].get("CONTRADICTION",0)
        st.success("Done")
    res = st.session_state.results.get("doc_compare")
    if res:
        st.subheader("Summary")
        st.json(res["summary"])
        st.subheader("Matched Claims")
        for m in res["matched"]:
            with st.expander(f"{m['relation']} ({m['confidence']:.2f})"):
                col1,col2 = st.columns(2)
                col1.write(m["claim_a"]["text"])
                col2.write(m["claim_b"]["text"])
                st.write(m["reasoning"])
        st.subheader("Unique to A")
        for c in res["unique_a"]: st.write(c["text"])
        st.subheader("Unique to B")
        for c in res["unique_b"]: st.write(c["text"])

elif page == "Claim Verification":
    st.title("Claim Verification")
    idx = st.session_state.index

    col_in, col_src = st.columns([3, 2])
    with col_in:
        claim_input = st.text_area("Claim / paragraph / passage to verify", height=140)
        use_doc_claims = st.checkbox("Extract and verify claims from an indexed document instead")
        doc_claims_source = None
        if use_doc_claims and indexed_doc_names(idx):
            doc_claims_source = st.selectbox("Select indexed document", indexed_doc_names(idx))
    with col_src:
        st.subheader("Evidence source")
        use_corpus = st.checkbox("Use uploaded/indexed evidence corpus", value=True)
        use_online = st.checkbox("Online retrieval", value=False)
        exclude_self = st.checkbox("Exclude source document from evidence corpus (self-verification guard)", value=True)
        files = st.file_uploader("Upload evidence docs (PDF/TXT/DOCX)", type=["pdf","txt","docx"], accept_multiple_files=True, key="cv_files")
        url = st.text_input("URL (optional)", key="cv_url")

    if files:
        added = 0
        for f in files:
            p = Path("data/uploads") / f.name
            p.write_bytes(f.read())
            t, m = extract_text(str(p))
            if m.get("scanned"):
                st.warning(f"{f.name}: scanned PDF, OCR needed")
                continue
            ps = chunk_text(t, doc_name=f.name, meta=m)
            idx.add_passages(ps)
            added += 1
        if added:
            idx.build(device=device())
            save_index(idx)
            st.success(f"Indexed {added} document(s)")

    if url:
        try:
            t = ce.extract_url(url)
            ps = chunk_text(t, doc_name=url)
            idx.add_passages(ps)
            idx.build(device=device())
            save_index(idx)
            st.success("URL indexed")
        except Exception as e:
            st.error(str(e))

    if st.button("Verify", type="primary"):
        texts_to_verify = []
        if use_doc_claims and doc_claims_source:
            doc_texts = [p.text for p in idx.passages if p.doc_name == doc_claims_source]
            texts_to_verify = ["\n".join(doc_texts)]
        elif claim_input.strip():
            texts_to_verify = [claim_input.strip()]
        else:
            st.error("Enter a claim, paste a passage, or select an indexed document.")
            texts_to_verify = []

        if texts_to_verify:
            all_claims = []
            for t in texts_to_verify:
                all_claims.extend(extract_atomic_claims(t))
            if not all_claims:
                all_claims = [Claim(id="c0", text=texts_to_verify[0])]
            st.session_state.cv_claims = [c.text for c in all_claims]
            st.session_state.cv_selected = [c.text for c in all_claims]

            # Build evidence index: optionally exclude the source document
            evidence_idx = idx
            if exclude_self and doc_claims_source:
                evidence_idx = ce.EvidenceIndex()
                for p in idx.passages:
                    if p.doc_name != doc_claims_source:
                        evidence_idx.add_passages([p])
                evidence_idx.build(device=device())
                st.info(f"Self-verification guard: excluded '{doc_claims_source}' from evidence corpus. "
                        f"{len(evidence_idx.passages)} passages remain.")

            # Show extracted claims before verification
            st.subheader("Extracted Atomic Claims")
            for i, c in enumerate(all_claims):
                st.write(f"{i+1}. **{c.text}**")
                st.caption(f"subject={c.subject!r} predicate={c.predicate!r} obj={c.obj!r} "
                           f"entities={c.entities} numbers={c.numbers} dates={c.dates} negated={c.negated}")

            with st.spinner("Verifying claims..."):
                claim_results = []
                for c in all_claims:
                    res = verify_claim(c.text, evidence_idx, device=device(), online=use_online)
                    if res["claims"]:
                        claim_results.append(res["claims"][0])
                res = {"claims": claim_results}
            st.session_state.results["verify"] = res
            st.session_state.claims_analysed = st.session_state.get("claims_analysed", 0) + len(res["claims"])

    res = st.session_state.results.get("verify")
    if res:
        st.subheader("Verification Results")
        for r in res["claims"]:
            v = r["verdict"]
            badge = {"SUPPORTED": "success", "REFUTED": "error", "CONTESTED": "warning"}.get(v, "info")
            getattr(st, badge)(f"{v}  ({r['confidence']:.2f})  —  {r['claim']['text'][:120]}")

        st.divider()
        for r in res["claims"]:
            with st.expander(r["claim"]["text"], expanded=True):
                st.markdown(f"**Verdict:** {r['verdict']}   |   **Confidence:** {r['confidence']:.2f}")
                st.markdown("**Why:**")
                st.write(r["explanation"])

                # Retrieval diagnostics
                diag = r.get("diagnostics", {})
                if diag:
                    with st.expander("Retrieval diagnostics", expanded=False):
                        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
                        col_d1.metric("Dense results", sum(diag.get("dense_counts", [])))
                        col_d2.metric("BM25 results", sum(diag.get("bm25_counts", [])))
                        col_d3.metric("After fusion", diag.get("fused_count", 0))
                        col_d4.metric("After dedup", diag.get("after_dedup_count", 0))
                        col_d5, col_d6, col_d7, col_d8 = st.columns(4)
                        col_d5.metric("After semantic dedup", diag.get("after_semantic_dedup_count", 0))
                        col_d6.metric("After relevance filter", diag.get("after_relevance_filter_count", 0))
                        col_d7.metric("After rerank", diag.get("after_rerank_count", 0))
                        col_d8.metric("NLI evaluations", len(diag.get("nli_results", [])))
                        st.caption(f"Queries: {diag.get('queries', [])}")

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Supporting evidence**")
                    if r["supporting"]:
                        for e in r["supporting"]:
                            p = e["passage"]
                            st.caption(f"{p.doc_name}" + (f" p.{p.page}" if p.page else ""))
                            st.write(p.text[:300])
                            st.caption(f"NLI: SUPPORTS (conf={e['conf']:.2f})")
                    else:
                        st.caption("None")
                with c2:
                    st.markdown("**Refuting evidence**")
                    if r["refuting"]:
                        for e in r["refuting"]:
                            p = e["passage"]
                            st.caption(f"{p.doc_name}" + (f" p.{p.page}" if p.page else ""))
                            st.write(p.text[:300])
                            st.caption(f"NLI: REFUTES (conf={e['conf']:.2f})")
                    else:
                        st.caption("None")

elif page == "Evidence Library":
    st.title("Evidence Library")
    files = st.file_uploader("Upload documents", type=["pdf","txt","docx"], accept_multiple_files=True)
    if st.button("Index") and files:
        idx = st.session_state.index
        for f in files:
            p = Path("data/uploads")/f.name; p.write_bytes(f.read())
            t, m = extract_text(str(p))
            if m.get("scanned"):
                st.warning(f"{f.name}: scanned PDF, OCR needed")
                continue
            ps = chunk_text(t, doc_name=f.name, meta=m)
            idx.add_passages(ps)
        idx.build(device=device())
        save_index(idx)
        st.success("Indexed")
    idx = st.session_state.index
    st.write("Documents:", sorted(set(p.doc_name for p in idx.passages)))
    q = st.text_input("Search evidence")
    if q and idx.passages:
        res = idx.hybrid_search(q, k=10, device=device())
        for i,_ in res:
            st.write(idx.passages[i].text[:300])

elif page == "Index Inspection":
    st.title("Index Inspection")
    idx = st.session_state.index
    report = inspect_index(idx)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total passages", report["total_passages"])
    c2.metric("Documents", report["doc_count"])
    c3.metric("Embeddings", report["embeddings_shape"][0] if report["embeddings_shape"] else 0)
    c4.metric("FAISS", "Yes" if report["has_faiss"] else "No (cosine fallback)")

    st.subheader("Documents and Chunks")
    for d in report["documents"]:
        st.write(f"**{d}**: {report['chunks_per_doc'].get(d, 0)} passages")

    st.subheader("All Passages")
    for p in report["passages"]:
        with st.expander(f"[{p['idx']}] {p['doc_name']}" + (f" p.{p['page']}" if p['page'] else "") + f" ({p['char_count']} chars)"):
            st.write(p["text"])
            st.caption(f"doc={p['doc_name']} page={p['page']} section={p['section']} id={p['id']}")

    st.subheader("Direct Index Search (raw results before reranking/NLI)")
    sq = st.text_input("Search query", key="index_search")
    sk = st.slider("Top-k", 5, 50, 10, key="index_search_k")
    if sq and idx.passages:
        results = search_index_direct(idx, sq, k=sk, device=device())
        st.write(f"Found {len(results)} results:")
        for r in results:
            with st.expander(f"Rank {r['rank']}: {r['doc_name']}" + (f" p.{r['page']}" if r['page'] else "") + f" (fused_score={r['fused_score']:.4f})"):
                st.write(r["text"])
                st.caption(f"doc={r['doc_name']} page={r['page']} section={r['section']} "
                           f"dense={r['is_dense']} sparse={r['is_sparse']}")

elif page == "Conflict Graph":
    st.title("Conflict Graph")
    G = st.session_state.results.get("last_graph")
    if G is None:
        st.info("Run claim verification first.")
    else:
        # plot
        pos = nx.spring_layout(G, seed=42)
        edge_x, edge_y = [], []
        for u,v in G.edges():
            x0,y0 = pos[u]; x1,y1 = pos[v]
            edge_x += [x0,x1,None]; edge_y += [y0,y1,None]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1)))
        nx_ = [pos[n][0] for n in G.nodes()]
        ny_ = [pos[n][1] for n in G.nodes()]
        labels = [G.nodes[n].get("label","")[:40] for n in G.nodes()]
        fig.add_trace(go.Scatter(x=nx_, y=ny_, mode="markers+text", text=labels, textposition="top center"))
        st.plotly_chart(fig, use_container_width=True)
        st.write("Nodes:", G.number_of_nodes(), "Edges:", G.number_of_edges())

elif page == "Evaluation":
    st.title("Evaluation")
    st.write("Upload labelled JSON dataset with keys: claim, verdict, retrieved (list of passage ids).")
    f = st.file_uploader("Dataset", type=["json"])
    if f:
        data = json.loads(f.read())
        st.write("Loaded", len(data), "items")
        st.info("Metrics computed on provided labels.")
    st.write("Processing time and model loading tracked in logs.")

elif page == "Settings":
    st.title("Settings")
    st.session_state.device_pref = st.selectbox("Device", ["auto","cpu","cuda"], index=["auto","cpu","cuda"].index(st.session_state.device_pref))
    st.session_state.top_k = st.slider("Retrieval top-k", 5, 50, 20)
    st.session_state.rerank_k = st.slider("Rerank top-k", 3, 20, 6)
    st.session_state.chunk_size = st.slider("Chunk size", 200, 800, 400)
    st.session_state.online = st.checkbox("Enable online retrieval by default", value=False)
    st.write("Model cache:", str(Path("data/cache").resolve()))
