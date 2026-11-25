from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import pandas as pd
from scipy.stats import hypergeom

from felica.pipeline import main
from felica.report import report_genes
from felica.report_enrichment import analyze, GeneLibrary, representative
from felica.report_sources import GeneSources
from test_pipeline import OfflineModel


class FunctionalReportTests(unittest.TestCase):
    def test_ora_includes_zero_hits_in_bh_and_requires_background(self):
        lib = SimpleNamespace(
            terms={
                "GO:1": ("hit", set(range(15))),
                "GO:2": ("no hit", set(range(50, 65))),
            }
        )
        genes = pd.DataFrame(
            {
                "report_gene": range(100),
                "p_val_adj": [0.001] * 10 + [1] * 90,
                "avg_log2FC": [2] * 10 + [0] * 90,
            }
        )
        rows, _, gsea = analyze(genes, lib, set(range(100)), "explicit", False, "test")
        expected = hypergeom.sf(9, 100, 15, 10)
        self.assertAlmostEqual(rows[0]["p_value"], expected)
        self.assertAlmostEqual(rows[0]["q_value"], 2 * expected)
        self.assertEqual(rows[1]["q_value"], 1)
        self.assertEqual(len(representative(rows, "ORA")), 1)
        self.assertIn("Skipped", gsea)
        self.assertFalse(analyze(genes, lib, set(range(100)), None, False, "test")[0])

    def test_gsea_requires_full_signed_ranking_and_has_leading_edge(self):
        lib = SimpleNamespace(
            terms={
                "GO:h": ("high", set(range(75, 95))),
                "GO:l": ("low", set(range(25))),
            }
        )
        genes = pd.DataFrame(
            {
                "report_gene": range(100),
                "p_val_adj": 1.0,
                "avg_log2FC": [(x - 50) / 25 for x in range(100)],
            }
        )

        def run(full):
            return analyze(genes, lib, set(range(100)), "full", full, "test")[0]

        self.assertFalse(run(False))
        rows = {r["go_id"]: r for r in run(True)}
        self.assertGreater(rows["GO:h"]["NES"], 0)
        self.assertLess(rows["GO:l"]["NES"], 0)
        self.assertTrue(set(rows["GO:h"]["genes"]) <= lib.terms["GO:h"][1])
        genes["avg_log2FC"] = genes.avg_log2FC.abs()
        self.assertFalse(run(True))

    def test_roles_follow_actual_candidate_even_on_fallback(self):
        lib = GeneLibrary("Drosophila")
        table = pd.DataFrame(
            {"gene": ["a", "unused"], "flybase_id": ["FBgn0000008", ""]}
        )
        table["report_gene"] = lib.map_table(table)
        rec = dict(
            markers=["a"],
            slg=[dict(gene="a", original_gene="a")],
            species="Drosophila",
            identity="final",
            judgement_candidates={"X": dict(identity="alternative", label="Neuron")},
            judgements=[
                dict(
                    candidate_assessments=[
                        dict(candidate_id="X", supporting_genes=["fbgn0000008"])
                    ]
                )
            ],
        )
        roles = report_genes(rec, table, lib)
        self.assertEqual(len(roles), 1)
        self.assertEqual(
            next(iter(roles.values())),
            ["Top 1 · a", "Judgement 1 · alternative · Neuron"],
        )

    def test_uniprot_and_pathway_records_are_species_scoped(self):
        def fetch(url, params=None):
            if "/gene/symbol" in url:
                return {
                    "reports": [
                        {
                            "gene": {
                                "tax_id": "10090",
                                "symbol": "Cd79a",
                                "gene_id": "12518",
                                "description": "CD79A",
                                "swiss_prot_accessions": ["P11911"],
                            }
                        }
                    ]
                }
            if "P11911.json" in url:
                return {
                    "primaryAccession": "P11911",
                    "organism": {"taxonId": 10090},
                    "comments": [],
                }
            if "QuickGO" in url:
                return {
                    "results": [
                        dict(
                            goAspect="biological_process",
                            geneProductId="UniProtKB:P11911",
                            taxonId=9606,
                            qualifier="",
                            goName="wrong species",
                            goId="GO:1",
                        )
                    ]
                }
            return [
                {"stId": "R-HSA-1", "displayName": "Human pathway"},
                {"stId": "R-MMU-2", "displayName": "Mouse pathway", "isInferred": True},
            ]

        with TemporaryDirectory() as temp:
            api = GeneSources(Path(temp), "Mouse", None)
            try:
                with patch.object(api, "fetch", side_effect=fetch):
                    rec = api.evidence("Cd79a", "MGI:101774")
                self.assertEqual(
                    [x["text"] for x in rec["pathways"]], ["Mouse pathway"]
                )
                self.assertEqual(
                    rec["pathways"][0]["evidence"], "Inferred from orthology"
                )
                self.assertFalse(
                    any(x["text"] == "wrong species" for x in rec["facts"])
                )
                with patch.object(
                    api, "fetch", side_effect=AssertionError("cache miss")
                ):
                    self.assertEqual(api.evidence("Cd79a", "MGI:101774"), rec)
            finally:
                api.session.close()

    def test_summary_uses_retrieved_function_and_skips_empty_evidence(self):
        info = dict(
            facts=[dict(kind="Function", text="Binds calcium.")],
            pathways=[],
            errors=[],
            accession="fixture",
            gene_id="1",
        )

        def ask(stage, messages, validate):
            self.assertEqual(stage, "report_gene_summary")
            self.assertIn("English", messages[0]["content"])
            self.assertIn("Binds calcium.", messages[1]["content"])
            result = {"summary": "The protein binds calcium."}
            validate(result)
            return result

        with TemporaryDirectory() as temp:
            api = GeneSources(
                Path(temp), "Human", SimpleNamespace(body=lambda m: m, ask=ask)
            )
            try:
                with patch.object(api, "evidence", return_value=info):
                    self.assertEqual(
                        api.describe("G", None)["summary"], "The protein binds calcium."
                    )
                with patch.object(api, "evidence", return_value=info | {"facts": []}):
                    self.assertIn(
                        "No functional annotation", api.describe("G", None)["summary"]
                    )
            finally:
                api.session.close()

    def test_cli_switch_changes_only_report_and_handles_old_runs(self):
        model = OfflineModel()
        model.client = SimpleNamespace(close=lambda: None)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            path = Path(tmp) / "markers.csv"
            path.write_text(
                "cluster,gene,avg_log2FC,pct.1,pct.2,p_val_adj\n0,Cd79a,2,.9,.1,.001\n0,Ms4a1,2.2,.85,.05,.001\n"
            )
            cmd = [
                "felica",
                "--markers",
                str(path),
                "--species",
                "Mouse",
                "--tissue",
                "<colon>",
                "--out",
                str(out),
            ]
            with (
                patch("felica.pipeline.Client", return_value=model),
                patch.object(sys, "argv", cmd),
            ):
                main()
            summary = (out / "annotations.tsv").read_bytes()
            first = (out / "report.html").read_text()
            self.assertIn("&lt;colon&gt;", first)
            self.assertNotIn("Marker functions", first)
            (
                out / "report.html"
            ).unlink()  # Simulate a completed run from before reports were added.
            mock_evidence = dict(
                summary="Gene role in English.", facts=[], pathways=[], errors=[]
            )
            with (
                patch("felica.pipeline.Client", return_value=model),
                patch(
                    "felica.pipeline.annotate",
                    side_effect=AssertionError("reran predictions"),
                ),
                patch.object(sys, "argv", cmd + ["--report", "detailed"]),
                patch.object(
                    GeneSources, "describe", return_value=mock_evidence
                ) as lookups,
            ):
                main()
            self.assertEqual(lookups.call_count, 2)
            details = (out / "report.html").read_text()
            self.assertIn("Gene role in English.", details)
            self.assertIn("Skipped", details)
            self.assertIn("Top 1", details)
            self.assertIn("report_data/", details)
            self.assertEqual(len(list((out / "report_data").glob("*.tsv"))), 1)
            self.assertEqual((out / "annotations.tsv").read_bytes(), summary)
            with (
                patch(
                    "felica.pipeline.Client",
                    side_effect=AssertionError("API client created"),
                ),
                patch.object(sys, "argv", cmd),
            ):
                main()
            self.assertEqual((out / "report.html").read_text(), first)


if __name__ == "__main__":
    unittest.main()
