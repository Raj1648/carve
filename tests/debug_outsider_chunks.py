import sys, os
sys.path.insert(0, '.')
import carve_engine as ce
t, m = ce.extract_text('test documents/outsiderreviewcomplex.txt')
ps = ce.chunk_text(t, doc_name='outsiderreviewcomplex.txt', meta=m)
print(f'Total chunks: {len(ps)}')
for i, p in enumerate(ps):
    safe = p.text.replace('\u20b9', 'Rs.')
    print(f'[{i}] ({len(p.text)} chars): {safe}')
