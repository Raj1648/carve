import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce

def clean(s):
    return s.replace('\u20b9','Rs.').encode('ascii','ignore').decode()

idx = ce.EvidenceIndex()
for name in ['companyreportcomplex.txt', 'outsiderreviewcomplex.txt']:
    t, m = ce.extract_text('test documents/' + name)
    ps = ce.chunk_text(t, doc_name=name, meta=m)
    idx.add_passages(ps)
idx.build(device='cpu')

claim = 'Northstar revenue was 480 crore in 2025.'
res = ce.verify_claim(claim, idx, device='cpu')
r = res['claims'][0]
print('verdict:', r['verdict'], 'conf:', r['confidence'])
print('num evidence:', len(r['evidence']))
for e in r['evidence']:
    p=e['passage']
    print('  ', e['nli'], round(e['conf'],2), 'rerank', round(e['rerank'],2), '|', clean(p.text[:70]))
print('supporting:', len(r['supporting']), 'refuting:', len(r['refuting']))
print(r['explanation'])
