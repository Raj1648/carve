"""Comprehensive diagnostic for Claim Verification pipeline using story1.txt"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce

def clean(s):
    return s.replace('\u20b9','Rs.').encode('ascii','ignore').decode()

print("=" * 70)
print("STAGE 1: TEXT EXTRACTION FROM story1.txt")
print("=" * 70)
t, m = ce.extract_text('test documents/story1.txt')
print(f"Extracted text length: {len(t)} chars")
print(f"Metadata: {m}")
print(f"Text preview: {clean(t[:200])}...")
print()

print("=" * 70)
print("STAGE 2: CHUNKING")
print("=" * 70)
ps = ce.chunk_text(t, doc_name='story1.txt', meta=m)
print(f"Number of chunks: {len(ps)}")
for i, p in enumerate(ps):
    print(f"  [{i}] doc={p.doc_name} page={p.page} section={p.section} ({len(p.text)} chars): {clean(p.text[:100])}")
print()

print("=" * 70)
print("STAGE 3: BUILD INDEX")
print("=" * 70)
idx = ce.EvidenceIndex()
idx.add_passages(ps)
idx.build(device='cpu')
print(f"Index built. Passages: {len(idx.passages)}")
print(f"Embeddings shape: {idx.embeddings.shape if idx.embeddings is not None else None}")
print(f"BM25: {idx.bm25 is not None}")
print(f"FAISS: {idx.faiss_index is not None}")
print(f"Doc names: {ce.indexed_doc_names(idx)}")
print()

print("=" * 70)
print("STAGE 4: CLAIM EXTRACTION")
print("=" * 70)
test_claims = [
    "Dr. Arjun Mehta resigned from his position as director of computational research in September 2025.",
    "Helios has no plans to establish a permanent research facility outside India.",
    "Dr. Arjun Mehta resigned from his position as director of computational research in September 2025 and also Helios has no plans to establish a permanent research facility outside India.",
]
for tc in test_claims:
    claims = ce.extract_atomic_claims(tc)
    print(f"\nInput: {tc}")
    print(f"Extracted {len(claims)} atomic claim(s):")
    for c in claims:
        print(f"  - text={c.text!r}")
        print(f"    subject={c.subject!r} predicate={c.predicate!r} obj={c.obj!r}")
        print(f"    entities={c.entities} numbers={c.numbers} dates={c.dates}")
        print(f"    negated={c.negated} modality={c.modality!r}")
print()

print("=" * 70)
print("STAGE 5: RETRIEVAL DIAGNOSTICS PER CLAIM")
print("=" * 70)
for tc in test_claims[:2]:  # test individual claims first
    claims = ce.extract_atomic_claims(tc)
    if not claims:
        claims = [ce.Claim(id="c0", text=tc)]
    for c in claims:
        print(f"\n--- Claim: {c.text} ---")
        qs = [c.text]
        if c.subject:
            qs.append((c.subject or "") + " " + (c.predicate or ""))
        for n in c.numbers[:2]:
            qs.append((c.subject or "") + " " + n)
        qs = [q for q in qs if q and len(q.strip()) > 3]
        qs = list(dict.fromkeys(qs))
        print(f"Queries: {qs}")

        candidate_indices = set()
        for q in qs:
            dense = idx.dense_search(q, k=20, device='cpu')
            sparse = idx.bm25_search(q, k=20)
            print(f"  Query: {q[:60]}...")
            print(f"    Dense results: {len(dense)} -> {dense[:5]}")
            print(f"    BM25 results: {len(sparse)} -> {sparse[:5]}")
            fused = ce.rrf_fuse([dense, sparse])
            print(f"    After RRF fusion: {len(fused)} -> {[i for i,_ in fused[:10]]}")
            for idx_, score in fused:
                candidate_indices.add(idx_)

        cand_list = sorted(candidate_indices)
        print(f"  Total candidates after fusion: {len(cand_list)}")

        # dedupe
        seen_texts = set()
        cand_unique = []
        for i in cand_list:
            key = re.sub(r"\s+", " ", idx.passages[i].text.lower())
            if key in seen_texts:
                continue
            seen_texts.add(key)
            cand_unique.append(i)
        print(f"  After dedup: {len(cand_unique)}")

        cand_passages = [idx.passages[i] for i in cand_unique]
        cand_passages = ce.dedupe_by_text(cand_passages)
        print(f"  After semantic dedup: {len(cand_passages)}")

        # relevance filter
        relevant = ce.relevance_filter(c.text, cand_passages, device='cpu', min_sim=0.30)
        print(f"  After relevance filter (min_sim=0.30): {len(relevant)}")
        for p, sim in relevant:
            print(f"    sim={sim:.3f} src={p.doc_name}: {clean(p.text[:80])}")

        if not relevant:
            relevant = [(p, 0.0) for p in cand_passages[:20]]
            print(f"  Fallback: using top 20 candidates with sim=0.0")

        # rerank
        rel_texts = [p.text for p, _ in relevant]
        if rel_texts:
            model = ce.get_rerank_model(device='cpu')
            pairs = [(c.text, t) for t in rel_texts]
            rs = model.predict(pairs)
            ranked = sorted(zip([p for p, _ in relevant], rs), key=lambda x: -float(x[1]))[:20]
            print(f"  After reranking: {len(ranked)}")
            for p, rscore in ranked[:5]:
                rsig = 1.0 / (1.0 + __import__('math').exp(-float(rscore)))
                print(f"    rerank_score={rscore:.3f} sigmoid={rsig:.3f} src={p.doc_name}: {clean(p.text[:80])}")
        else:
            print("  No passages to rerank!")

print()
print("=" * 70)
print("STAGE 6: FULL VERIFY_CLAIM")
print("=" * 70)
for tc in test_claims:
    print(f"\n>>> Verifying: {tc[:80]}...")
    res = ce.verify_claim(tc, idx, device='cpu')
    for r in res['claims']:
        print(f"  Claim: {r['claim']['text']}")
        print(f"  Verdict: {r['verdict']} (conf={r['confidence']:.2f})")
        print(f"  Evidence count: {len(r['evidence'])}")
        for e in r['evidence']:
            p = e['passage']
            print(f"    nli={e['nli']} conf={e['conf']:.2f} override={e['override']} src={p.doc_name}: {clean(p.text[:100])}")
        print(f"  Supporting: {len(r['supporting'])}, Refuting: {len(r['refuting'])}")
