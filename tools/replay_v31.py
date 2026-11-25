"""Replay the historical release-routing comparison. Requires the archived experiment directory."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import numpy as np
from felica import judgement, markers
from felica.common import ONTOLOGY, SPECIES, digest, resource, save
from felica.ensemble import annotate_candidates
from felica.fisher import enrich
from felica.ontology import Mapper
from felica.pipeline import canonical_gene, measured_stats, read_table, reference_data


def replay(archive):
    base = archive / "input_experiments"
    source = base / "adaptive_fisher_v2/verified_worm_reporter"
    v31 = base / "adaptive_fisher_v31"

    def tsv(path, **kw):
        return pd.read_csv(path, sep="\t", dtype={"unit": str}, low_memory=False, **kw)

    key = ["species", "unit"]
    original = (
        tsv(source / "all_original_llm_candidates_canonical.tsv")
        .fillna({"pred_ids_mapping_v2": ""})
        .rename(columns={"pred_ids_mapping_v2": "pred_ids"})
        .groupby(key)
    )
    fisher = (
        tsv(source / "fisher_components.tsv.gz")
        .fillna({"overlap_genes": ""})
        .groupby(key)
    )
    weights = tsv(source / "sample_weights_frozen.tsv").set_index(key)
    routes = tsv(v31 / "decision_audit.tsv").set_index(key)
    final = tsv(
        v31 / "selected_top1_frozen.tsv", usecols=key + ["pred", "candidate_identity"]
    ).set_index(key)
    manifests = tsv(v31 / "sample_manifest.tsv").set_index(key)
    samples = (
        tsv(
            base / "slg_four_rag_judge/candidate_manifest.tsv",
            usecols=key + ["cluster", "markers_top10", "species_prompt", "tissue"],
        )
        .drop_duplicates(key)
        .set_index(key)
    )
    audits = tsv(source / "sample_input_audit.tsv.gz")
    counts = Counter()
    label_sources = {}
    mappers = {}
    gene_scores = defaultdict(lambda: defaultdict(dict))
    for (species, path), batch in audits.groupby(["species", "source_file"]):
        legacy_path = Path(path)
        if species not in label_sources:
            label_sources[species] = reference_data(species)
            mappers[species] = Mapper(ONTOLOGY[species], None)
            for stage in ("pair", "noise"):
                cache = (
                    archive
                    / legacy_path.parent.name
                    / "celltyper_topk"
                    / f"ctx_gobp_{stage}_cache.jsonl"
                )
                with cache.open() as stream:
                    for line in stream:
                        r = json.loads(line)
                        s = gene_scores[(r["species"], r["tissue"])][
                            r["gene"].casefold()
                        ]
                        s.update(
                            {
                                k: r[k]
                                for k in ("identity", "discrimination", "noise")
                                if k in r
                            }
                        )
        evidence = label_sources[species]
        marker_path = archive / legacy_path.parent.name / legacy_path.name
        table = read_table(marker_path)
        table["canonical_gene"] = [
            canonical_gene(species, g, i)
            for g, i in zip(table.gene, table.get("flybase_id", [""] * len(table)))
        ]
        background = set(table.canonical_gene)
        if species == "C. elegans":
            background &= set(resource("worm_panel"))
        clusters = table.groupby(table.cluster.str.strip(), sort=False)
        for audit in batch.to_dict("records"):
            unit = audit["unit"]
            k = (species, unit)
            sid = routes.loc[k, "sample_id"]
            sample = samples.loc[k]
            cluster = str(
                audit["source_cluster"]
                if pd.notna(audit["source_cluster"])
                else sample.cluster
            )
            sub = clusters.get_group(cluster)
            stats = measured_stats(sub)
            candidates = original.get_group(k).to_dict("records")
            expected = routes.loc[k]
            assert sample.species_prompt == SPECIES[species]
            gene_rows, _, _ = markers.prepare(sub, species)
            _, genes = markers.rank_genes(
                gene_rows[cluster],
                gene_scores[(SPECIES[species], sample.tissue)],
                species,
            )
            assert genes == sample.markers_top10.split(", "), k
            counts["slg_top10_verified"] += 1
            for candidate in candidates:
                identity, _ = mappers[species].map(
                    candidate["pred"], species, sample.tissue
                )
                assert identity == candidate["candidate_identity"], (
                    k,
                    candidate["pred"],
                )
                counts["original_candidate_mappings_verified"] += 1
            archived_fisher = fisher.get_group(k)
            query = set(
                sub.loc[
                    (sub.avg_log2FC > 0.25) & (sub.p_val_adj < 0.05), "canonical_gene"
                ]
            )
            recomputed, weight, summary = enrich(
                species,
                unit,
                background,
                query,
                resource(species)["edges"],
                resource(ONTOLOGY[species] + "_terms"),
                audit["background_policy"],
            )
            columns = ["N", "n", "K", "overlap", "neg_log10_padj", "fisher_score"]
            old = archived_fisher.set_index("candidate_identity").sort_index()
            new = pd.DataFrame(recomputed).set_index("candidate_identity").sort_index()
            assert old.index.equals(new.index), k
            np.testing.assert_allclose(
                old[columns], new[columns], rtol=1e-9, atol=1e-12, err_msg=str(k)
            )
            np.testing.assert_allclose(
                [weight["llm_weight"], summary["marker_drop_stability"]],
                weights.loc[k, ["llm_weight_v1", "T_stability"]].to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-12,
                err_msg=str(k),
            )
            counts["raw_fisher_verified"] += 1

            def adjudicate(rows):
                first = json.loads((v31 / "inputs" / f"{sid}_0.json").read_text())[
                    "request"
                ]
                common = json.loads(first["input"][1]["content"])
                shared, cards, cids, _ = judgement.build_evidence(
                    species,
                    sid,
                    pd.DataFrame(rows),
                    stats,
                    [g.strip() for g in sample.markers_top10.split(",")],
                    evidence,
                    common,
                    dict(
                        background_policy=common["sample_evidence"]["background_policy"]
                    ),
                )
                reverse = {v: k for k, v in cids.items()} | {"ABSTAIN": "ABSTAIN"}
                decisions = []
                for order, body in enumerate(
                    judgement.make_requests(shared, cards, sid, first["model"])
                ):
                    data = json.loads(
                        (v31 / "inputs" / f"{sid}_{order}.json").read_text()
                    )
                    if body != data["request"]:
                        for j, (x, y) in enumerate(
                            zip(body["input"], data["request"]["input"])
                        ):
                            if x != y:
                                raise AssertionError(
                                    f"Changed request message {j}: {k}, order {order}"
                                )
                        raise AssertionError(f"Changed request settings {k}")
                    assert digest(body) == manifests.loc[k, f"request_hash_{order}"]
                    reply = json.loads(
                        (v31 / "responses" / f"{sid}_{order}.json").read_text()
                    )
                    assert reply["request_hash"] == digest(body)
                    judgement.validate_result(reply["result"], body)
                    decisions.append(reverse[reply["result"]["selected_candidate_id"]])
                    counts["identical_requests"] += 1
                return decisions

            result = annotate_candidates(
                candidates,
                archived_fisher.to_dict("records"),
                weights.loc[k, "llm_weight_v1"],
                lambda c: c["judge_score"],
                adjudicate,
            )
            assert (
                "C_" + digest([sid, result["selected_identity"]])[:10]
                == expected.selected_candidate_id
            ), k
            if result["decision_path"] != "first_matches_fallback":
                assert result["decision_path"] == expected.decision_rule, k
            assert (result["selected_identity"], result["prediction"]) == tuple(
                final.loc[k, ["candidate_identity", "pred"]]
            ), k
            counts[result["decision_path"]] += 1
            counts["clusters"] += 1
            counts["fallback_computed"] += int(result["fallback_computed"])
            counts["candidate_scores_requested"] += len(result["individual_scores"])
            counts["judgements_requested"] += len(result["choices"])
        print(species, marker_path.name, counts["clusters"], flush=True)
    assert counts["clusters"] == 574 and counts["identical_requests"] == 1148
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = replay(args.archive)
    print(json.dumps(result, indent=2))
    if args.save:
        save(args.save, result)
