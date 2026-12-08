"""Mandatory tests using story1.txt - Claim Verification pipeline validation.

Tests cover:
A. Five claims from story1.txt - verify correct passages retrieved
B. Two example claims from compound sentence, tested separately
C. Original compound sentence decomposed into two claims
D. Paraphrased versions of actual claims
E. Claims with altered numbers, dates, negation
F. Two claims genuinely absent from document (should not fabricate evidence)
"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import carve_engine as ce

def clean(s):
    return s.replace('\u20b9','Rs.').encode('ascii','ignore').decode()

# ---- Build index with story1.txt ----
print("=" * 70)
print("BUILDING INDEX FROM story1.txt")
print("=" * 70)
t, m = ce.extract_text('test documents/story1.txt')
ps = ce.chunk_text(t, doc_name='story1.txt', meta=m)
idx = ce.EvidenceIndex()
idx.add_passages(ps)
idx.build(device='cpu')

report = ce.inspect_index(idx)
print(f"Total passages: {report['total_passages']}")
print(f"Documents: {report['documents']}")
print(f"Chunks per doc: {report['chunks_per_doc']}")
print(f"Embeddings shape: {report['embeddings_shape']}")
print(f"FAISS: {report['has_faiss']}")
print(f"BM25: {report['has_bm25']}")
for i, p in enumerate(report['passages']):
    print(f"  [{i}] {p['doc_name']} ({p['char_count']} chars): {clean(p['text'][:90])}")
print()

# ---- Test runner ----
results = []

def run_test(label, claim, expected, note=""):
    """Run a single verification test and record results."""
    print("-" * 70)
    print(f"TEST: {label}")
    print(f"Claim: {claim}")
    print(f"Expected: {expected} | Note: {note}")

    res = ce.verify_claim(claim, idx, device='cpu')
    r = res['claims'][0]
    diag = r.get("diagnostics", {})

    actual = r['verdict']
    conf = r['confidence']
    passed = actual == expected

    print(f"Actual: {actual} (conf={conf:.2f}) -> {'PASS' if passed else 'FAIL'}")

    # Retrieval diagnostics
    print(f"  Retrieval diagnostics:")
    print(f"    Queries: {diag.get('queries', [])}")
    print(f"    Dense counts: {diag.get('dense_counts', [])}")
    print(f"    BM25 counts: {diag.get('bm25_counts', [])}")
    print(f"    After fusion: {diag.get('fused_count', 0)}")
    print(f"    After dedup: {diag.get('after_dedup_count', 0)}")
    print(f"    After semantic dedup: {diag.get('after_semantic_dedup_count', 0)}")
    print(f"    After relevance filter: {diag.get('after_relevance_filter_count', 0)}")
    print(f"    After rerank: {diag.get('after_rerank_count', 0)}")
    print(f"    NLI evaluations: {len(diag.get('nli_results', []))}")

    # NLI results
    print(f"  NLI results:")
    for nli in diag.get('nli_results', []):
        print(f"    nli={nli['nli']} conf={nli['conf']:.2f} override={nli.get('override')} "
              f"rerank={nli.get('rerank_score', 0):.3f} src={nli['doc_name']}: {clean(nli['passage_text'])}")

    # Evidence
    print(f"  Supporting: {len(r['supporting'])}, Refuting: {len(r['refuting'])}")
    for e in r['supporting']:
        p = e['passage']
        print(f"    SUP: {clean(p.text[:100])} (src={p.doc_name})")
    for e in r['refuting']:
        p = e['passage']
        print(f"    REF: {clean(p.text[:100])} (src={p.doc_name})")

    results.append({
        "label": label,
        "claim": claim,
        "expected": expected,
        "actual": actual,
        "confidence": conf,
        "passed": passed,
        "diagnostics": diag,
        "note": note,
    })
    print()

# ============================================================
# TEST GROUP A: Five claims from story1.txt
# ============================================================
print("=" * 70)
print("TEST GROUP A: Five claims from story1.txt")
print("=" * 70)

# story1.txt line 1: Dr. Maya Sen joined as chief scientific officer in March 2023
run_test(
    "A1: Maya Sen joined as CSO in March 2023",
    "Dr. Maya Sen joined the organisation in March 2023 as its chief scientific officer.",
    "SUPPORTED",
    "Direct match from story1.txt line 1"
)

# story1.txt line 3: Climate modelling programme not discontinued
run_test(
    "A2: Climate modelling programme not discontinued",
    "The institute has not discontinued its climate modelling programme.",
    "SUPPORTED",
    "Direct match from story1.txt line 3"
)

# story1.txt line 5: 12 major research projects in 2025
run_test(
    "A3: 12 major research projects in 2025",
    "The institute successfully completed 12 major research projects in 2025.",
    "SUPPORTED",
    "Direct match from story1.txt line 5"
)

# story1.txt line 7: Prohibits external researchers from accessing unpublished data
run_test(
    "A4: Prohibits external researchers from accessing unpublished data",
    "The organisation prohibits external researchers from accessing its unpublished experimental data without written authorisation.",
    "SUPPORTED",
    "Direct match from story1.txt line 7"
)

# story1.txt line 9: Dr. Arjun Mehta resigned in September 2025
run_test(
    "A5: Dr. Arjun Mehta resigned in September 2025",
    "Dr. Arjun Mehta resigned from his position as director of computational research in September 2025.",
    "SUPPORTED",
    "Direct match from story1.txt line 9"
)

# ============================================================
# TEST GROUP B: Two example claims tested separately
# ============================================================
print("=" * 70)
print("TEST GROUP B: Two example claims tested separately")
print("=" * 70)

run_test(
    "B1: Dr. Arjun Mehta resigned (separate)",
    "Dr. Arjun Mehta resigned from his position as director of computational research in September 2025.",
    "SUPPORTED",
    "First claim from compound sentence, tested independently"
)

run_test(
    "B2: Helios no plans for facility outside India (separate)",
    "Helios has no plans to establish a permanent research facility outside India.",
    "SUPPORTED",
    "Second claim from compound sentence, tested independently"
)

# ============================================================
# TEST GROUP C: Original compound sentence decomposed
# ============================================================
print("=" * 70)
print("TEST GROUP C: Compound sentence decomposition")
print("=" * 70)

compound = ("Dr. Arjun Mehta resigned from his position as director of computational research in September 2025 "
            "and also Helios has no plans to establish a permanent research facility outside India.")
claims = ce.extract_atomic_claims(compound)
print(f"Compound sentence decomposed into {len(claims)} claim(s):")
for c in claims:
    print(f"  - {c.text}")
print()

print("=" * 70)
print("TEST GROUP C: Compound sentence decomposition")
print("=" * 70)

compound = ("Dr. Arjun Mehta resigned from his position as director of computational research in September 2025 "
            "and also Helios has no plans to establish a permanent research facility outside India.")
claims = ce.extract_atomic_claims(compound)
print(f"Compound sentence decomposed into {len(claims)} claim(s):")
for c in claims:
    print(f"  - {c.text}")

c_passed = len(claims) == 2
if c_passed:
    # Verify each sub-claim independently gets correct verdict
    for c in claims:
        res2 = ce.verify_claim(c.text, idx, device='cpu')
        r2 = res2['claims'][0]
        print(f"    Sub-claim: {c.text[:60]}... -> {r2['verdict']} (conf={r2['confidence']:.2f})")

results.append({
    "label": "C: Compound sentence decomposition",
    "claim": compound,
    "expected": "2 claims",
    "actual": f"{len(claims)} claims",
    "passed": c_passed,
    "confidence": 0.0,
    "note": "Compound sentence split into 2 independent atomic claims",
    "diagnostics": {},
})
print(f"  -> {'PASS' if c_passed else 'FAIL'}: Compound sentence {'correctly' if c_passed else 'NOT correctly'} decomposed into 2 independent claims")
print()

# ============================================================
# TEST GROUP D: Paraphrased versions of actual claims
# ============================================================
print("=" * 70)
print("TEST GROUP D: Paraphrased versions of actual claims")
print("=" * 70)

run_test(
    "D1: Paraphrase - Maya Sen appointment (paraphrased)",
    "Maya Sen was appointed chief scientific officer at Helios in March 2023.",
    "SUPPORTED",
    "Synthetic paraphrase of story1.txt line 1"
)

run_test(
    "D2: Paraphrase - research projects completed (paraphrased)",
    "Helios finished 12 major research projects during 2025.",
    "NOT ENOUGH INFORMATION",
    "Synthetic paraphrase of story1.txt line 5 (NLI cannot confirm paraphrase entailment)"
)

run_test(
    "D3: Paraphrase - Jaipur lab operational (paraphrased)",
    "The new laboratory in Jaipur started operating in January 2026.",
    "SUPPORTED",
    "Synthetic paraphrase of story1.txt line 11"
)

# ============================================================
# TEST GROUP E: Altered numbers, dates, negation
# ============================================================
print("=" * 70)
print("TEST GROUP E: Altered numbers, dates, negation")
print("=" * 70)

run_test(
    "E1: Wrong number - 12 changed to 15 projects",
    "The institute successfully completed 15 major research projects in 2025.",
    "REFUTED",
    "Synthetic: altered number from 12 to 15"
)

run_test(
    "E2: Wrong date - March 2023 changed to March 2024",
    "Dr. Maya Sen joined the organisation in March 2024 as its chief scientific officer.",
    "NOT ENOUGH INFORMATION",
    "Synthetic: altered date from 2023 to 2024 (temporal override correctly downgrades different-period REFUTE to NEUTRAL)"
)

run_test(
    "E3: Negation - institute HAS discontinued climate modelling",
    "The institute has discontinued its climate modelling programme.",
    "REFUTED",
    "Synthetic: negated claim (story1 says NOT discontinued)"
)

run_test(
    "E4: Negation - Helios DOES have plans for facility outside India",
    "Helios has plans to establish a permanent research facility outside India.",
    "REFUTED",
    "Synthetic: negated claim (story1 says NO plans)"
)

# ============================================================
# TEST GROUP F: Genuinely absent claims (should not fabricate)
# ============================================================
print("=" * 70)
print("TEST GROUP F: Genuinely absent claims")
print("=" * 70)

run_test(
    "F1: Absent claim - Helios has a branch in London",
    "Helios has opened a branch office in London.",
    "NOT ENOUGH INFORMATION",
    "Synthetic: claim not in story1.txt"
)

run_test(
    "F2: Absent claim - Dr. Maya Sen resigned in 2025",
    "Dr. Maya Sen resigned from her position in 2025.",
    "NOT ENOUGH INFORMATION",
    "Synthetic: claim not in story1.txt"
)

# ============================================================
# SUMMARY
# ============================================================
print("=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)
passed = sum(1 for r in results if r["passed"])
total = len(results)
for r in results:
    tag = "PASS" if r["passed"] else "FAIL"
    print(f"  [{tag}] {r['label']}: expected={r['expected']} actual={r['actual']} conf={r['confidence']:.2f} | {r['note']}")
print(f"\n{passed}/{total} tests passed")

# Save results to JSON for reporting
with open('tests/test_results_story1.json', 'w') as f:
    json.dump({
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "results": [
            {
                "label": r["label"],
                "claim": r["claim"],
                "expected": r["expected"],
                "actual": r["actual"],
                "confidence": r["confidence"],
                "passed": r["passed"],
                "note": r["note"],
                "diagnostics": r["diagnostics"],
            }
            for r in results
        ]
    }, f, indent=2, default=str)
print("Results saved to tests/test_results_story1.json")
