import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce

def clean(s):
    return s.replace('\u20b9','Rs.').encode('ascii','ignore').decode()

def show(claim, names):
    idx = ce.EvidenceIndex()
    for name in names:
        t, m = ce.extract_text('test documents/' + name)
        ps = ce.chunk_text(t, doc_name=name, meta=m)
        idx.add_passages(ps)
    idx.build(device='cpu')
    res = ce.verify_claim(claim, idx, device='cpu')
    r = res['claims'][0]
    print('=== %s -> %s (conf=%.2f)' % (clean(claim), r['verdict'], r['confidence']))
    for e in r['evidence']:
        print('   ', e['nli'], round(e['conf'],2), round(e['rerank'],2), '|', clean(e['passage'].doc_name), '|', clean(e['passage'].text[:75]))
    print()

show('Northstar revenue was 480 crore in 2025.', ['companyreportcomplex.txt'])
show('Northstar operates 14 regional offices in India and an international office in Singapore.', ['companyreportcomplex.txt','outsiderreviewcomplex.txt'])
