"""FELICA v3.1 annotation from a single dataset's marker statistics."""

import argparse
import hashlib
import json
import logging
import multiprocessing
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from filelock import FileLock
from . import judgement, markers, prompts
from .common import ONTOLOGY, SPECIES, digest, map_with_progress, resource, save
from .client import Client, ConcurrentClient
from .ensemble import annotate_candidates
from .fisher import enrich_cluster
from .ontology import Mapper
from .report import write_report

STATS = ["avg_log2FC", "pct.1", "pct.2", "p_val_adj"]
VERSION = "3.1-bounded-standard.1"


def read_table(path):
    sep = "\t" if ".tsv" in path.suffixes else ","
    table = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    required = {"gene", "cluster", *STATS}
    if not required <= set(table):
        raise ValueError(f"Missing marker columns: {sorted(required - set(table))}")
    for col in ("gene", "cluster"):
        table[col] = table[col].str.strip()
    # Some FlyBase exports encode an unmeasured, unnamed feature as literal "nan".
    # The fly gene "na" is a real gene and must retain its stable identifier.
    missing = table.gene.isin(["", "nan", "NaN", "<NA>"])
    if "flybase_id" in table:
        stable = table.flybase_id.str.strip()
        table["gene"] = table.gene.mask(
            missing & stable.str.fullmatch(r"FBgn\d+", case=False), stable
        )
        missing = table.gene.isin(["", "nan", "NaN", "<NA>"])
    table = table.loc[~missing].copy()
    for col in ("gene", "cluster"):
        if table[col].eq("").any() or table.empty:
            raise ValueError(f"Expected nonempty {col} values")
    for col in STATS:
        table[col] = table[col].astype(float)
        if not np.isfinite(table[col]).all() or (
            col != "avg_log2FC" and not table[col].between(0, 1).all()
        ):
            raise ValueError(f"Invalid marker statistics in {col}")
    return table


def reference_data(sp):
    data = resource(sp)
    edges = {
        (sp, ident, g): tuple(src)
        for ident, gs in data["edges"].items()
        for g, src in gs.items()
    }
    sources = {(sp, i): set().union(*gs.values()) for i, gs in data["edges"].items()}
    return SimpleNamespace(
        edges=edges,
        catalog=data["catalog"],
        profile_sources=sources,
        arab_symbols=resource("arab_aliases")["display"] if sp == "Arabidopsis" else {},
    )


def canonical_gene(sp, g, stable):
    if sp == "Drosophila" and re.fullmatch(r"FBgn\d+", stable, re.I):
        return stable.casefold()
    if sp == "Arabidopsis":
        if re.fullmatch(r"AT[1-5CM]G\d{5}(?:\.\d+)?", g, re.I):
            return g.split(".")[0].casefold()
        return resource("arab_aliases")["canonical"].get(
            g.casefold(), "symbol:" + g.casefold()
        )
    return g.casefold()


def measured_stats(sub):
    fields = [
        "avg_log2FC",
        "pct.1",
        "pct.2",
        "p_val",
        "p_val_adj",
        "n_cells",
        "n_cells_sample",
    ]
    grouped = defaultdict(list)
    for row in sub.sort_values("avg_log2FC", ascending=False, kind="stable").to_dict(
        "records"
    ):
        grouped[row["canonical_gene"]].append(
            dict(gene=row["gene"], **{k: row.get(k) for k in fields})
        )
    return grouped


def four_valid(result):
    rows = result["candidates"]
    if len(rows) != 4 or not all(
        isinstance(r[k], str) and r[k].strip()
        for r in rows
        for k in ["cell_type", "rationale"]
    ):
        raise ValueError("Expected four nonempty cell names and rationales")
    if len({r["cell_type"].strip().casefold() for r in rows}) != 4:
        raise ValueError("Expected distinct generated labels")


def score_valid(result):
    v = result["reasonableness_score"]
    if (
        type(v) is not int
        or not 0 <= v <= 100
        or not isinstance(result["assessment"], str)
        or not result["assessment"].strip()
    ):
        raise ValueError("Invalid candidate score or assessment")


def annotate(
    table,
    sp,
    tissue,
    dataset,
    out,
    api,
    stage="unknown",
    full_background=False,
    *,
    workers=1,
    slg_workers=None,
    fisher_workers=1,
    mapping_workers=1,
    target_clusters=None,
    report="annotation",
    report_background=None,
):
    if report not in ("annotation", "detailed") or (
        report_background is not None and report != "detailed"
    ):
        raise ValueError("Choose report='detailed' to supply an enrichment background")
    if slg_workers is None:
        slg_workers = workers
    if min(workers, slg_workers, fisher_workers, mapping_workers) < 1:
        raise ValueError("Worker counts must be positive")
    table = table.copy()
    table["canonical_gene"] = [
        canonical_gene(sp, g, i.strip())
        for g, i in zip(table.gene, table.get("flybase_id", [""] * len(table)))
    ]
    report_table = table
    background = set(table.canonical_gene)
    policy = (
        "full_table_gene_universe"
        if full_background
        else "dataset_all_cluster_marker_union_PROXY"
    )
    if sp == "C. elegans":
        background &= set(resource("worm_panel"))
        policy = "Combined_verified_panel: intersection of assayed test genes and frozen reference panel"
    if target_clusters is not None:
        table = table.loc[table.cluster.isin(target_clusters)]
        if set(table.cluster) != set(target_clusters):
            raise ValueError("Unknown target clusters")
    groups = table.groupby("cluster", sort=False)
    if not len(groups):
        raise ValueError("Expected at least one cluster to annotate")
    significant = table.loc[
        (table.avg_log2FC > 0.25) & (table.p_val_adj < 0.05),
        ["cluster", "canonical_gene"],
    ]
    queries = (
        significant.groupby("cluster", sort=False).canonical_gene.agg(set).to_dict()
    )

    def map_candidate(proposal):
        return mapper.map(proposal["cell_type"], sp, tissue)

    def annotate_cluster(group):
        cluster, sub = group
        unit = f"{dataset}|{cluster}"
        sid = digest([sp, unit])[:20]
        selected_genes, top10 = ranked[cluster]
        sample = dict(
            species_prompt=SPECIES[sp], tissue=tissue, markers_top10=", ".join(top10)
        )
        body = api.body(prompts.generate_messages(sample))
        proposals = annotation_api.ask("generate", body, four_valid)["candidates"]
        candidates = []
        mappings = (
            mapping_pool.map(map_candidate, proposals)
            if mapping_pool
            else map(map_candidate, proposals)
        )
        for rank, (r, (ident, ids)) in enumerate(
            zip(proposals, mappings, strict=True), 1
        ):
            candidates.append(
                dict(
                    candidate_identity=ident,
                    pred_ids=ids,
                    candidate_rank=rank,
                    pred=r["cell_type"],
                    rationale=r["rationale"],
                )
            )
        refs, weights, summary = (
            fisher_futures[cluster].result()
            if fisher_futures
            else enrich_cluster(
                sp, unit, background, queries.get(cluster, set()), policy
            )
        )
        shared_input = dict(
            species=SPECIES[sp],
            tissue=tissue,
            sample_stage=stage,
            sample_evidence=summary,
        )
        reports = []
        judgement_candidates = {}

        def score(c):
            result = annotation_api.ask(
                "score", api.body(prompts.score_messages(sample | c)), score_valid
            )
            c["assessment"] = result["assessment"]
            return result["reasonableness_score"]

        def adjudicate(rows):
            shared, cards, cids, _ = judgement.build_evidence(
                sp,
                sid,
                pd.DataFrame(rows),
                measured_stats(sub),
                top10,
                evidence,
                shared_input,
                dict(background_policy=policy),
            )
            reverse = {cid: ident for ident, cid in cids.items()} | {
                "ABSTAIN": "ABSTAIN"
            }
            judgement_candidates.update(
                {
                    cids[r["candidate_identity"]]: {
                        "identity": r["candidate_identity"],
                        "label": r["pred"],
                    }
                    for r in rows
                }
            )
            for body in judgement.make_requests(shared, cards, sid, api.model):
                result = annotation_api.ask(
                    "judgement", body, lambda d: judgement.validate_result(d, body)
                )
                reports.append(result)
                yield reverse[result["selected_candidate_id"]]

        result = annotate_candidates(
            candidates, refs, weights["llm_weight"], score, adjudicate
        )
        record = dict(
            cluster=cluster,
            unit=unit,
            species=sp,
            tissue=tissue,
            markers=top10,
            prediction=result["prediction"],
            identity=result["selected_identity"],
            decision_path=result["decision_path"],
        )
        save(
            out / "clusters" / f"{sid}.json",
            dict(
                **record,
                candidates=candidates,
                judgement_candidates=judgement_candidates,
                judgements=reports,
                decision=result,
                slg=selected_genes,
                fisher=refs,
                weights=weights,
                sample_evidence=summary,
            ),
        )
        return record

    with ExitStack() as stack:
        fisher_futures = {}
        if fisher_workers > 1:
            processes = min(fisher_workers, len(groups))
            # In a single cluster the SciPy threads work while the parent awaits
            # marker requests. Across clusters use clean processes for each CPU job.
            pool = stack.enter_context(
                ThreadPoolExecutor(1)
                if processes == 1
                else ProcessPoolExecutor(
                    processes, mp_context=multiprocessing.get_context("spawn")
                )
            )
            for cluster in groups.indices:
                fisher_futures[cluster] = pool.submit(
                    enrich_cluster,
                    sp,
                    f"{dataset}|{cluster}",
                    background,
                    queries.get(cluster, set()),
                    policy,
                    fisher_workers // processes,
                )
        ranked = markers.select(table, sp, SPECIES[sp], tissue, api, slg_workers)
        evidence = reference_data(sp)
        annotation_api = (
            ConcurrentClient(api, max(workers, mapping_workers))
            if mapping_workers > 1
            else api
        )
        mapper = Mapper(ONTOLOGY[sp], annotation_api)
        mapping_pool = (
            stack.enter_context(ThreadPoolExecutor(mapping_workers))
            if mapping_workers > 1
            else None
        )
        summaries = list(
            map_with_progress(
                annotate_cluster, groups, len(groups), workers, "Annotating clusters"
            )
        )
    target = out / "annotations.tsv"
    tmp = target.with_suffix(".tmp")
    pd.DataFrame(summaries).drop(columns="markers").to_csv(tmp, sep="\t", index=False)
    tmp.replace(target)
    write_report(
        out,
        summaries,
        report_table,
        sp,
        tissue,
        dataset,
        api,
        mode=report,
        full=full_background,
        background_path=report_background,
    )
    return summaries


def main():
    parser = argparse.ArgumentParser(prog="felica", description=__doc__)
    parser.add_argument("--markers", type=Path, required=True)
    parser.add_argument("--species", choices=SPECIES, required=True)
    parser.add_argument("--tissue", required=True)
    parser.add_argument(
        "--dataset", help="Dataset identifier (default: marker file stem)"
    )
    parser.add_argument("--sample-stage", default="unknown")
    parser.add_argument(
        "--full-gene-table",
        action="store_true",
        help="Mark a full tested-gene table for judgement evidence and enable signed GSEA in detailed reports",
    )
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument(
        "--workers",
        "--cluster-workers",
        type=int,
        default=1,
        help="Maximum parallel cluster workflows",
    )
    parser.add_argument(
        "--slg-workers",
        type=int,
        help="Maximum parallel SLG requests (defaults to --workers)",
    )
    parser.add_argument(
        "--mapping-workers",
        type=int,
        default=1,
        help="Shared pool for independent candidate-to-ontology lookups across clusters",
    )
    parser.add_argument(
        "--fisher-workers",
        type=int,
        default=1,
        help="Local Fisher CPU budget shared across clusters and within small cluster sets",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--report",
        choices=("annotation", "detailed"),
        default="annotation",
        help="HTML report contents (default: annotation only)",
    )
    parser.add_argument(
        "--report-background",
        type=Path,
        help="Optional ORA background for a detailed report: one tested gene ID per line, no header",
    )
    args = parser.parse_args()
    if args.report_background is not None and (
        args.report != "detailed" or not args.report_background.is_file()
    ):
        parser.error(
            "--report-background requires --report detailed and an existing file"
        )
    if min(args.workers, args.fisher_workers, args.mapping_workers) < 1 or (
        args.slg_workers is not None and args.slg_workers < 1
    ):
        parser.error("Worker counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    dataset = args.dataset or args.markers.stem
    with FileLock(str(args.out / "run.lock"), timeout=0):
        with args.markers.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        settings = dict(
            version=VERSION,
            species=args.species,
            tissue=args.tissue,
            dataset=dataset,
            sample_stage=args.sample_stage,
            full_background=args.full_gene_table,
            model=args.model,
            markers_sha256=sha,
        )
        path = args.out / "run.json"
        existing_run = path.exists()
        if existing_run and settings != json.loads(path.read_text()):
            parser.error(
                "This output directory belongs to different inputs or settings. Choose another --out."
            )
        save(path, settings)
        table = read_table(args.markers)
        saved_annotations = args.out / "annotations.tsv"
        if existing_run and saved_annotations.is_file():
            previous = pd.read_csv(
                saved_annotations, sep="\t", dtype=str, keep_default_na=False
            )
            expected = list(table.cluster.drop_duplicates())
            fields = {
                "cluster",
                "unit",
                "species",
                "tissue",
                "prediction",
                "identity",
                "decision_path",
            }
            if (
                fields <= set(previous.columns)
                and list(previous.cluster) == expected
                and list(previous.unit)
                == [f"{dataset}|{cluster}" for cluster in expected]
                and previous.species.eq(args.species).all()
                and previous.tissue.eq(args.tissue).all()
                and previous[["prediction", "identity", "decision_path"]]
                .ne("")
                .all()
                .all()
                and all(
                    (
                        args.out
                        / "clusters"
                        / (digest([args.species, unit])[:20] + ".json")
                    ).is_file()
                    for unit in previous.unit
                )
            ):
                api = (
                    Client(args.model, args.out / "cache")
                    if args.report == "detailed"
                    else None
                )
                try:
                    write_report(
                        args.out,
                        previous.to_dict("records"),
                        table,
                        args.species,
                        args.tissue,
                        dataset,
                        api,
                        mode=args.report,
                        full=args.full_gene_table,
                        background_path=args.report_background,
                    )
                finally:
                    if api:
                        api.client.close()
                logging.info(
                    "Saved %s using completed annotations", args.out / "report.html"
                )
                return
        api = Client(args.model, args.out / "cache")
        try:
            annotate(
                table,
                args.species,
                args.tissue,
                dataset,
                args.out,
                api,
                args.sample_stage,
                args.full_gene_table,
                workers=args.workers,
                slg_workers=args.slg_workers,
                fisher_workers=args.fisher_workers,
                mapping_workers=args.mapping_workers,
                report=args.report,
                report_background=args.report_background,
            )
        finally:
            api.client.close()
        logging.info("Saved %s and report.html", args.out / "annotations.tsv")
