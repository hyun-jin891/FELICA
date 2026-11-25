import unittest
from felica.ensemble import annotate_candidates


def candidate(name, rank, identity=None):
    return dict(
        candidate_identity=identity or name,
        pred_ids=identity or name,
        pred=name,
        candidate_rank=rank,
    )


def reference(name, fisher=1.0, q=0.001):
    return dict(
        candidate_identity=name,
        pred=name,
        pred_ids=name,
        fisher_score=fisher,
        p_adj=q,
        fisher_present=True,
    )


class Routing(unittest.TestCase):
    def test_first_matches_fallback_skips_reverse(self):
        def decisions(rows):
            yield "B"
            self.fail("unnecessary reverse judgement")

        result = annotate_candidates(
            [candidate("A", 1)],
            [reference("B")],
            0.4,
            lambda _: 90,
            decisions,
        )
        self.assertEqual(result["prediction"], "B")
        self.assertEqual(result["choices"], ["B"])
        self.assertEqual(result["reverse_skip_reason"], "first_matches_fallback")

    def test_duplicate_display_name_but_different_scores(self):
        candidates = [
            candidate("Treg", 1, "T"),
            candidate("T cell", 2),
            candidate("regulatory T cell", 3, "T"),
        ]
        calls = []

        def score(c):
            calls.append(c["candidate_rank"])
            return {1: 50, 2: 30, 3: 90}[c["candidate_rank"]]

        def judge(rows):
            self.assertEqual(
                next(r["pred"] for r in rows if r["candidate_identity"] == "T"),
                "regulatory T cell",
            )
            return "T", "T"

        result = annotate_candidates(candidates, [reference("B")], 0.5, score, judge)
        self.assertEqual(calls, [1, 3])
        self.assertEqual(result["decision_path"], "agreement")

    def test_nonsignificant_fisher_can_enter_shortlist(self):
        result = annotate_candidates(
            [candidate("A", 1)],
            [reference("B", q=0.2)],
            0.95,
            lambda _: 2,
            lambda _: ("A", "A"),
        )
        self.assertEqual(result["shortlist"], ["A", "B"])
        self.assertEqual(result["prediction"], "A")
        self.assertTrue(result["fallback_computed"])

    def test_unresolved_judgement_scores_once(self):
        for votes, reason in [
            (("A", "B"), "order_disagreement_fallback"),
            (("ABSTAIN", "B"), "abstention_fallback"),
            (("A", "ABSTAIN"), "abstention_fallback"),
        ]:
            result = annotate_candidates(
                [candidate("A", 1)],
                [reference("B")],
                0.4,
                lambda _: 90,
                lambda _: votes,
            )
            self.assertEqual(result["decision_path"], reason)
            self.assertEqual(result["prediction"], "B")
            self.assertEqual(result["individual_scores"], {})
            self.assertEqual(
                result["choices"], list(votes[:1] if votes[0] == "ABSTAIN" else votes)
            )

    def test_invalid_judgement_is_an_error(self):
        with self.assertRaises(ValueError):
            annotate_candidates(
                [candidate("A", 1)],
                [reference("B")],
                0.4,
                lambda _: 90,
                lambda _: ("C", "C"),
            )

    def test_single_canonical_identity(self):
        result = annotate_candidates(
            [candidate("A", 1)],
            [reference("A")],
            0.4,
            lambda _: self.fail("unexpected scoring"),
            lambda _: self.fail("unexpected judgement"),
        )
        self.assertEqual(result["decision_path"], "single_candidate")
