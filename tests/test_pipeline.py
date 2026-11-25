"""Offline integration test using real packaged ontologies, GO, and reference profiles."""

import json
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch
import pandas as pd
from felica.pipeline import annotate
from felica import markers
from felica.client import Client
from felica.common import map_with_progress, resource


class OfflineModel:
    model = "offline-test"
    body = Client.body

    def ask(self, stage, body, check):
        if stage in ("pair", "noise"):
            content = body["input"][-1]["content"]
            value = {}
            for g in ["Cd79a", "Ms4a1"]:
                if "\n" + g + ":" in content:
                    value[g] = (
                        {"identity": 0.9, "discrimination": 0.8}
                        if stage == "pair"
                        else 0.1
                    )
        elif stage == "generate":
            value = {
                "candidates": [
                    dict(cell_type=p, rationale="Observed marker support")
                    for p in ["B cell", "T cell", "plasma cell", "macrophage"]
                ]
            }
        elif stage == "score":
            value = dict(reasonableness_score=80, assessment="Supported")
        elif stage == "judgement":
            cards = json.loads(body["input"][-1]["content"])["candidates"]
            chosen = next(c for c in cards if c["annotation"] == "B cell")
            value = dict(
                selected_candidate_id=chosen["candidate_id"],
                decision_reason="Lineage support",
                candidate_assessments=[
                    dict(
                        candidate_id=c["candidate_id"],
                        supporting_genes=[],
                        support_reason="Measured markers",
                        distinguishing_reason="Relative marker overlap",
                        conflicts_or_unknowns=[],
                        supported_resolution="broad_type",
                        resolution_reason="Broad identity",
                    )
                    for c in cards
                ],
            )
        else:
            raise AssertionError(f"Unexpected stage {stage}")
        check(value)
        return value


class Pipeline(unittest.TestCase):
    def test_slow_first_cluster_does_not_idle_other_workers(self):
        from threading import Event

        fifth_started = Event()

        def task(i):
            if i == 0:
                self.assertTrue(fifth_started.wait(timeout=5))
            if i == 4:
                fifth_started.set()
            return i

        self.assertEqual(
            list(map_with_progress(task, range(6), 6, 2, "clusters")), list(range(6))
        )

    def test_overlapped_fisher_produces_identical_reports(self):
        table = pd.DataFrame(
            {
                "cluster": ["0", "0", "1", "1"],
                "gene": ["Cd79a", "Ms4a1", "Cd79a", "Ms4a1"],
                "avg_log2FC": [2.1, 2.3, 2.9, 1.5],
                "p_val_adj": [0.001, 0.002, 0.004, 0.001],
                "pct.1": [0.9, 0.8, 0.8, 0.6],
                "pct.2": [0.2, 0.1, 0.15, 0.1],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            reports = []
            for slots, cores in [(1, 1), (4, 2)]:
                output = Path(tmp) / str(cores)
                model = OfflineModel()
                if cores > 1:
                    both_started = Barrier(2)
                    original_ask = model.ask

                    def concurrent_ask(stage, body, validate):
                        if stage == "generate":
                            both_started.wait(timeout=10)
                        return original_ask(stage, body, validate)

                    model.ask = concurrent_ask
                annotate(
                    table,
                    "Mouse",
                    "colon",
                    "test",
                    output,
                    model,
                    workers=cores,
                    slg_workers=slots,
                    fisher_workers=cores,
                    mapping_workers=cores,
                )
                reports.append(
                    {
                        p.name: json.loads(p.read_text())
                        for p in (output / "clusters").glob("*.json")
                    }
                )
            self.assertEqual(len(reports[0]), 2)
            self.assertEqual(*reports)

    def test_raw_table_to_annotation(self):
        table = pd.DataFrame(
            dict(
                cluster=["0", "0", "0"],
                gene=["Cd79a", "Ms4a1", "Actb"],
                avg_log2FC=[2.1, 2.3, 0.0],
                p_val_adj=[0.001, 0.002, 1.0],
                **{"pct.1": [0.9, 0.8, 0.9], "pct.2": [0.2, 0.1, 0.9]},
            )
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("felica.pipeline.markers.select", wraps=markers.select) as select,
        ):
            rows = annotate(
                table,
                "Mouse",
                "colon",
                "test",
                Path(tmp),
                OfflineModel(),
                workers=1,
                slg_workers=2,
            )
            self.assertEqual(select.call_args.args[-1], 2)
            self.assertEqual(rows[0]["identity"], "ONT:CL:0000236")
            self.assertEqual(rows[0]["decision_path"], "first_matches_fallback")
            self.assertTrue((Path(tmp) / "annotations.tsv").exists())
            report = json.loads(
                next((Path(tmp) / "clusters").glob("*.json")).read_text()
            )
            self.assertEqual(len(report["judgements"]), 1)
            self.assertEqual(
                report["decision"]["reverse_skip_reason"], "first_matches_fallback"
            )
            for response in report["judgements"]:
                selected = response["selected_candidate_id"]
                self.assertEqual(
                    report["judgement_candidates"][selected]["label"], "B cell"
                )
            self.assertEqual(len(report["fisher"]), len(resource("Mouse")["edges"]))
