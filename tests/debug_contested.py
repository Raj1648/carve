import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce

def clean(s):
    return s.replace('\u20b9','Rs.').encode('ascii','ignore').decode()

# Build both-doc index
idx = ce.EvidenceIndex()
for name in ['companyreportcomplex.txt', 'outsiderreviewcomplex.txt']:
    t, m = ce.extract_text('test documents/' + name)
    ps = ce.chunk_text(t, doc_name=name, meta=m)
    idx.add_passages(ps)
idx.build(device='cpu')

print(f"Total passages: {len(idx.passages)}")
for i, p in enumerate(idx.passages):
    print(f"  [{i}] {p.doc_name} ({len(p.text)} chars): {clean(p.text[:100])}")
print()

claim = 'Northstar employed 3,600 people as of December 2025.'
res = ce.verify_claim(claim, idx, device='cpu')
r = res['claims'][0]
print(f"Claim: {claim}")
print(f"Verdict: {r['verdict']} (conf={r['confidence']:.2f})")
print()
print("Evidence:")
for e in r['evidence']:
    p = e['passage']
    print(f"  nli={e['nli']} conf={e['conf']:.2f} override={e.get('override')} src={p.doc_name}")
    print(f"    {clean(p.text[:120])}")
print()
print("Diagnostics:")
diag = r.get('diagnostics', {})
print(f"  Queries: {diag.get('queries', [])}")
print(f"  After fusion: {diag.get('fused_count', 0)}")
print(f"  After relevance filter: {diag.get('after_relevance_filter_count', 0)}")
print(f"  NLI results:")
for nli in diag.get('nli_results', []):
    print(f"    nli={nli['nli']} conf={nli['conf']:.2f} override={nli.get('override')} src={nli['doc_name']}: {clean(nli['passage_text'])}")
