import unittest
from unittest.mock import patch
import spacy

import carve_engine as ce


class CarveFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blank_nlp = spacy.blank("en")
        cls.blank_nlp.add_pipe("sentencizer")

    def test_clean_text_handles_newlines_and_spacing(self):
        self.assertEqual(ce.clean_text("a   b\r\n\r\n\r\nc"), "a b\n\nc")

    def test_compound_claim_is_split_without_parser_model(self):
        text = (
            "Dr. Arjun Mehta resigned from his position as director of computational "
            "research in September 2025 and also Helios has no plans to establish "
            "a permanent research facility outside India."
        )
        with patch.object(ce, "get_spacy", return_value=self.blank_nlp):
            claims = ce.extract_atomic_claims(text)
        self.assertEqual(len(claims), 2)
        self.assertIn("Arjun Mehta", claims[0].text)
        self.assertIn("Helios", claims[1].text)

    def test_page_aware_chunking(self):
        text = "[PAGE 1]\nFirst sentence. Second sentence.\n[PAGE 2]\nThird sentence."
        with patch.object(ce, "get_spacy", return_value=self.blank_nlp):
            passages = ce.chunk_text(text, doc_name="sample.txt")
        self.assertEqual([p.page for p in passages], [1, 2])
        self.assertIn("First sentence", passages[0].text)
        self.assertIn("Third sentence", passages[1].text)

    def test_reindex_replaces_existing_document_chunks(self):
        index = ce.EvidenceIndex()
        index.add_passages([ce.Passage(id="old", text="old text", doc_name="same.txt")])
        index.add_passages([ce.Passage(id="new", text="new text", doc_name="same.txt")])
        self.assertEqual(len(index.passages), 1)
        self.assertEqual(index.passages[0].text, "new text")

    def test_bm25_does_not_return_zero_score_documents(self):
        index = ce.EvidenceIndex()
        index.passages = [
            ce.Passage(id="a", text="Northstar employed 4200 people", doc_name="a.txt"),
            ce.Passage(id="b", text="Operating expenditure was 72 crore", doc_name="b.txt"),
        ]
        index.bm25 = ce.build_bm25([p.text for p in index.passages])
        self.assertEqual(index.bm25_search("Northstar employed", 10), [0])
        self.assertEqual(index.bm25_search("quantum banana", 10), [])

    def test_empty_index_is_reported_explicitly(self):
        result = ce.verify_claim("A factual claim.", ce.EvidenceIndex())
        item = result["claims"][0]
        self.assertEqual(item["verdict"], "NOT ENOUGH INFORMATION")
        self.assertEqual(item["diagnostics"]["failure"], "empty_evidence_index")
        self.assertEqual(item["diagnostics"]["index_passages"], 0)

    def test_verdict_aggregation_uses_nli_not_reranker_logit(self):
        support = {
            "passage": ce.Passage(id="1", text="Evidence supports the claim.", doc_name="a.txt"),
            "nli": "SUPPORTS", "conf": 0.91, "rerank": -8.0
        }
        verdict, confidence, _, supporting, refuting = ce.aggregate_verdict(
            "The claim.", [support]
        )
        self.assertEqual(verdict, "SUPPORTED")
        self.assertAlmostEqual(confidence, 0.91)
        self.assertEqual(len(supporting), 1)
        self.assertEqual(len(refuting), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
