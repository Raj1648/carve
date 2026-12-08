import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce

def clean(s):
    return s.replace('\u20b9','Rs.').encode('ascii','ignore').decode()

idx = ce.EvidenceIndex()
for name in ['companyreportcomplex.txt', 'outsiderreviewcomplex.txt']:
    t, m = ce.extract_text('test documents/' + name)
    ps = ce.chunk_text(t, doc_name=name, meta=m)
    idx.add_passages(ps)
print("total passages:", len(idx.passages))
for i,p in enumerate(idx.passages):
    print(i, p.doc_name, '|', clean(p.text[:70]))
idx.build(device='cpu')
print("embeddings:", None if idx.embeddings is None else idx.embeddings.shape)
print("faiss:", idx.faiss_index)

claim = 'Northstar revenue was 480 crore in 2025.'
c = ce.extract_atomic_claims(claim)[0]
print('claim subject:', c.subject, 'pred:', c.predicate, 'nums:', c.numbers, 'dates:', c.dates)
qs = [c.text]
if c.subject:
    qs.append((c.subject or "") + " " + (c.predicate or ""))
for n in c.numbers[:2]:
    qs.append((c.subject or "") + " " + n)
qs = [q for q in qs if q and len(q.strip()) > 3]
qs = list(dict.fromkeys(qs))
print('queries:', qs)
cand = set()
for q in qs:
    for i, s in idx.hybrid_search(q, k=10, device='cpu'):
        cand.add(i)
print('candidates:', sorted(cand))
cand_list = sorted(cand)
seen_texts=set(); cand_unique=[]
for i in cand_list:
    key = re.sub(r"\s+"," ",idx.passages[i].text.lower())
    if key in seen_texts: continue
    seen_texts.add(key); cand_unique.append(i)
cand_passages = [idx.passages[i] for i in cand_unique]
cand_passages = ce.dedupe_by_text(cand_passages)
print('unique cand:', [clean(p.text[:60]) for p in cand_passages])
relevant = ce.relevance_filter(claim, cand_passages, device='cpu', min_sim=0.30)
print('relevant:', [(clean(p.text[:50]), round(s,3)) for p,s in relevant])
