import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce

def clean(s):
    return s.replace('\u20b9','Rs.').encode('ascii','ignore').decode()

def build_idx(names):
    idx = ce.EvidenceIndex()
    for name in names:
        t, m = ce.extract_text('test documents/' + name)
        ps = ce.chunk_text(t, doc_name=name, meta=m)
        idx.add_passages(ps)
    idx.build(device='cpu')
    return idx

# corpus with ONLY companyreportcomplex (clean single-doc tests)
idx_single = build_idx(['companyreportcomplex.txt'])

tests = [
    # (corpus, claim, expected, note)
    (idx_single, 'Northstar employed 3,600 people as of December 2025.', 'SUPPORTED', 'direct support'),
    (idx_single, 'Northstar employed 5,000 people as of December 2025.', 'REFUTED', 'wrong number'),
    (idx_single, 'Northstar employed 4,200 people in December 2024.', 'NOT ENOUGH INFORMATION', 'different reporting period'),
    (idx_single, 'Northstar revenue was 480 crore in 2025.', 'SUPPORTED', 'direct support'),
    (idx_single, 'Northstar revenue was 100 crore in 2025.', 'REFUTED', 'wrong number'),
    (idx_single, 'Northstar has 20,000 engineers.', 'NOT ENOUGH INFORMATION', 'no relevant evidence'),
    (idx_single, 'Northstar does not plan any research centre.', 'REFUTED', 'negation: doc says plans Chennai centre'),
    (idx_single, 'Northstar plans a new research centre in Chennai by 2027.', 'SUPPORTED', 'direct support'),
    (idx_single, 'Northstar cloud outage lasted 7 hours in August 2025.', 'SUPPORTED', 'direct support'),
    (idx_single, 'Northstar cloud outage lasted 70 minutes in August 2025.', 'REFUTED', 'contradicts 7 hours'),
]

passed = 0
total = 0
for idx, claim, expected, note in tests:
    total += 1
    res = ce.verify_claim(claim, idx, device='cpu')
    r = res['claims'][0]
    ok = r['verdict'] == expected
    passed += ok
    tag = '[PASS]' if ok else '[FAIL]'
    print("%s exp=%-26s got=%-26s conf=%.2f | %s  (%s)" % (tag, expected, r['verdict'], r['confidence'], clean(claim), note))
    if r['supporting']:
        print('      SUP:', clean(r['supporting'][0]['passage'].text[:70]))
    if r['refuting']:
        print('      REF:', clean(r['refuting'][0]['passage'].text[:70]))

# CONTESTED test: BOTH complex docs (they disagree on employees and R&D)
idx_both = build_idx(['companyreportcomplex.txt', 'outsiderreviewcomplex.txt'])
contested_tests = [
    ('Northstar employed 3,600 people as of December 2025.', 'CONTESTED', 'docs disagree: 3600 vs 3850'),
    ('Northstar R&D expenditure was 64 crore in 2025.', 'CONTESTED', 'docs disagree: 64 vs 70'),
    ('Northstar operates 14 regional offices in India and an international office in Singapore.', 'CONTESTED', 'docs disagree: Singapore office yes/no'),
    ('Northstar cloud outage lasted 7 hours in August 2025.', 'CONTESTED', 'docs disagree: 7 hours vs 70 minutes'),
]
for claim, expected, note in contested_tests:
    total += 1
    res = ce.verify_claim(claim, idx_both, device='cpu')
    r = res['claims'][0]
    ok = r['verdict'] == expected
    passed += ok
    tag = '[PASS]' if ok else '[FAIL]'
    print("%s exp=%-26s got=%-26s conf=%.2f | %s  (%s)" % (tag, expected, r['verdict'], r['confidence'], clean(claim), note))
    if r['supporting']:
        print('      SUP:', clean(r['supporting'][0]['passage'].text[:70]))
    if r['refuting']:
        print('      REF:', clean(r['refuting'][0]['passage'].text[:70]))

# story1 vs story2: negation + paraphrase + contradiction
idx_story = build_idx(['story1.txt', 'story2.txt'])
story_tests = [
    ('Helios has no plans to establish a permanent research facility outside India.', 'CONTESTED', 'story2 says considering overseas centre'),
    ('The institute received a government research grant worth 8 crore in 2025.', 'SUPPORTED', 'story2: received 8 crore funding'),
    ('The institute prohibits external researchers from accessing unpublished data.', 'CONTESTED', 'story2 says may access without permission'),
    ('Dr. Maya Sen joined as chief scientific officer in March 2023.', 'SUPPORTED', 'paraphrase agreement'),
    ('The institute discontinued its climate modelling programme.', 'REFUTED', 'both say continues/not discontinued'),
]
for claim, expected, note in story_tests:
    total += 1
    res = ce.verify_claim(claim, idx_story, device='cpu')
    r = res['claims'][0]
    ok = r['verdict'] == expected
    passed += ok
    tag = '[PASS]' if ok else '[FAIL]'
    print("%s exp=%-26s got=%-26s conf=%.2f | %s  (%s)" % (tag, expected, r['verdict'], r['confidence'], clean(claim), note))
    if r['supporting']:
        print('      SUP:', clean(r['supporting'][0]['passage'].text[:70]))
    if r['refuting']:
        print('      REF:', clean(r['refuting'][0]['passage'].text[:70]))

print("\n%d/%d passed" % (passed, total))
