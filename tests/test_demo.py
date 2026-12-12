import unittest

from demo import MODES, search, synthetic_index


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = self.enterContext(synthetic_index())

    def test_four_modes(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                result = search(self.index, mode=mode)
                self.assertEqual(result.citations[0].clause_id, "transfer")
                self.assertNotIn("escalate", [c.clause_id for c in result.citations])

    def test_role_boundaries(self):
        def ids(role):
            return {c.clause_id for c in search(self.index, role=role).citations}
        self.assertEqual(ids("viewer"), {"transfer", "receipt"})
        self.assertEqual(ids("reviewer") - ids("viewer"), {"duplicate"})
        self.assertEqual(ids("supervisor") - ids("reviewer"), {"escalate"})

    def test_time_and_tenant(self):
        for args in (dict(day="2025-12-31"), dict(tenant="other")):
            result = search(self.index, **args)
            self.assertEqual(result.abstention_reason, "no_eligible_candidates")
            self.assertFalse(result.citations)

    def test_unrelated_query(self):
        result = search(self.index, query="astronomy")
        self.assertEqual(result.abstention_reason, "low_confidence")
        self.assertFalse(result.citations)

    def test_tamper_detection(self):
        citation = search(self.index).citations[0]
        self.index.verifier.verify(citation)
        for alteration in ({"quote": "edited"}, {"start_char": 1}, {"corpus_sha256": "f"*64}):
            with self.assertRaises(ValueError):
                self.index.verifier.verify(citation.model_copy(update=alteration))
