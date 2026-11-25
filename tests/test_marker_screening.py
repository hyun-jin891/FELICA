import unittest

from felica.markers import rank_genes, select_prepared


class MarkerScreening(unittest.TestCase):
    def test_second_pass_recovers_a_gene_from_outside_the_optimistic_top_ten(self):
        names = [f"G{i:02}" for i in range(20)]
        rows = [
            dict(gene=g, gene_key=g.lower(), original_gene=g, raw_rank=1.0)
            for g in names
        ]
        scores = {
            g.lower(): dict(
                identity=0.9 if i < 10 else 0.85 if i < 15 else 0.1,
                discrimination=0.5,
                noise=1.0 if i < 10 else 0.0,
            )
            for i, g in enumerate(names)
        }
        seen = []

        def request(stage, batch):
            if stage == "noise":
                seen.append(list(batch))
                return {g.lower(): scores[g.lower()]["noise"] for g in batch}
            return {g.lower(): scores[g.lower()] for g in batch}

        ranked, markers = select_prepared({"0": rows}, names, "Mouse", request)["0"]
        self.assertEqual(seen, [names[:5], names[5:10], names[10:15]])
        self.assertEqual(markers, rank_genes(rows, scores, "Mouse")[1])
        self.assertEqual(markers[:5], names[10:15])
        self.assertEqual(sum(row["noise_measured"] for row in ranked), 15)

    def test_two_pass_preserves_ties_cross_cluster_and_original_groups(self):
        names = [f"G{i:02}" for i in range(40)]
        records = {
            cluster: [
                dict(
                    gene=g,
                    gene_key=g.lower(),
                    original_gene=g,
                    raw_rank=float(i if cluster == "A" else 39 - i),
                )
                for i, g in enumerate(names)
            ]
            for cluster in ("A", "B")
        }
        scores = {
            g.lower(): dict(
                identity=0.95 if i < 22 else 0.1,
                discrimination=0.6,
                noise=0.8 if i % 2 else 0.2,
            )
            for i, g in enumerate(names)
        }
        seen = {"pair": [], "noise": []}

        def request(stage, batch):
            seen[stage].append(tuple(batch))
            return {
                g.lower(): scores[g.lower()]["noise"]
                if stage == "noise"
                else scores[g.lower()]
                for g in batch
            }

        result = select_prepared(records, names, "Mouse", request)
        self.assertLess(len(seen["noise"]), len(seen["pair"]))
        self.assertEqual(len(seen["noise"]), len(set(seen["noise"])))
        self.assertTrue(set(seen["noise"]).issubset(seen["pair"]))
        for cluster, rows in records.items():
            self.assertEqual(result[cluster][1], rank_genes(rows, scores, "Mouse")[1])
            self.assertTrue(any(r["slg_score"] is None for r in result[cluster][0]))
