"""Cluster-level enrichment in the supplied marker table (independent of annotation)."""

import re

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from .common import digest, resource

FIELDS = [
    "method",
    "go_id",
    "term",
    "background_size",
    "query_size",
    "set_size",
    "overlap",
    "fold_enrichment",
    "NES",
    "p_value",
    "q_value",
    "genes",
]
MIN_SIZE, MAX_SIZE = 15, 500


class GeneLibrary:
    def __init__(self, species):
        data = resource(species + "_report_go")
        self.species = species
        self.source = data["source"]
        self.sha = data["gaf_sha256"]
        self.genes = data["genes"]
        self.aliases = data["aliases"]
        self.folded = {}
        for name, idx in self.aliases.items():
            lower = name.casefold()
            if self.folded.setdefault(lower, idx) != idx:
                self.folded[lower] = -1
        self.terms = {
            go: (name, frozenset(members))
            for go, (name, members) in data["terms"].items()
        }

    def resolve(self, name):
        name = str(name).strip()
        if self.species == "Arabidopsis":
            name = re.sub(r"^(AT[1-5CM]G\d{5})\.\d+$", r"\1", name, flags=re.I)
        idx = self.aliases.get(name, self.folded.get(name.casefold()))
        return idx if idx is not None and idx >= 0 else "input:" + name

    def label(self, gene):
        return (
            self.genes[gene][1]
            if isinstance(gene, int)
            else gene.removeprefix("input:")
        )

    def map_table(self, table):
        stable_col = {"Drosophila": "flybase_id", "C. elegans": "wormbase_id"}.get(
            self.species
        )
        if stable_col not in table.columns:
            return [self.resolve(gene) for gene in table.gene]
        mapped = []
        for gene, stable in zip(table.gene, table[stable_col]):
            if isinstance(stable, str) and stable.strip():
                primary = self.resolve(stable)
                if isinstance(primary, int):
                    mapped.append(primary)
                    continue
                symbol = self.resolve(gene)
                mapped.append(symbol if isinstance(symbol, int) else primary)
            else:
                mapped.append(self.resolve(gene))
        return mapped


def bh(p):
    p = np.asarray(p)
    order = np.argsort(p, kind="stable")
    sorted_q = np.minimum.accumulate(
        (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1]
    )[::-1]
    q = np.empty_like(sorted_q)
    q[order] = np.minimum(1, sorted_q)
    return q


def analyze(cluster, library, background, scope, full, seed_key):
    ranked = (
        cluster.assign(magnitude=cluster.avg_log2FC.abs())
        .sort_values("magnitude", ascending=False, kind="stable")
        .drop_duplicates("report_gene")
    )
    scores = dict(zip(ranked.report_gene, ranked.avg_log2FC))
    query = (
        set(
            cluster.loc[
                (cluster.avg_log2FC > 0.25) & (cluster.p_val_adj < 0.05), "report_gene"
            ]
        )
        & background
    )
    rows = []
    if scope and query and len(query) < len(background):
        for go, (term, members) in library.terms.items():
            size = len(members & background)
            if MIN_SIZE <= size <= MAX_SIZE and size < len(background):
                hits = sorted(members & query)
                rows.append(
                    dict(
                        method="ORA",
                        go_id=go,
                        term=term,
                        background_size=len(background),
                        query_size=len(query),
                        set_size=size,
                        overlap=len(hits),
                        fold_enrichment=len(hits)
                        * len(background)
                        / (len(query) * size),
                        genes=hits,
                    )
                )
        if rows:
            p = hypergeom.sf(
                np.array([r["overlap"] for r in rows]) - 1,
                len(background),
                [r["set_size"] for r in rows],
                len(query),
            )
            for row, raw, adjusted in zip(rows, p, bh(p)):
                row.update(p_value=float(raw), q_value=float(adjusted))
    ora_note = (
        "Tested using " + scope
        if rows
        else "Skipped: no usable background, informative query, or eligible GO sets."
    )
    gsea_note = "Skipped: requires a full tested-gene table with both positive and negative fold changes."
    if full and min(scores.values()) < 0 < max(scores.values()):
        # Supplying integer indices encoded as strings avoids gene-symbol collisions in GSEApy.
        sets = {
            go: [str(g) for g in members.intersection(scores)]
            for go, (_, members) in library.terms.items()
        }
        sets = {
            go: members
            for go, members in sets.items()
            if MIN_SIZE <= len(members) <= MAX_SIZE and len(members) < len(scores)
        }
        gsea_note = "Skipped: no GO sets in the eligible size range."
        if sets:
            import gseapy

            order = sorted(scores, key=lambda g: (-scores[g], str(g)))
            ranking = pd.DataFrame(
                [(str(g), scores[g]) for g in order], columns=["gene", "score"]
            )
            seed = int(digest(seed_key)[:8], 16) % 2147483647
            analysis = gseapy.prerank(
                rnk=ranking,
                gene_sets=sets,
                min_size=MIN_SIZE,
                max_size=MAX_SIZE,
                permutation_num=1000,
                weight=1,
                threads=1,
                seed=seed,
                outdir=None,
                no_plot=True,
                ascending=None,
                verbose=False,
            )
            for go, result in analysis.results.items():
                vals = [float(result[k]) for k in ("nes", "pval", "fdr")]
                # A permutation distribution may be undefined for a direction.
                nes, pval, qval = [
                    v if np.isfinite(v) and (i == 0 or 0 <= v <= 1) else None
                    for i, v in enumerate(vals)
                ]
                leading = [
                    int(g) for g in (result.get("lead_genes") or "").split(";") if g
                ]
                rows.append(
                    dict(
                        method="GSEA",
                        go_id=go,
                        term=library.terms[go][0],
                        background_size=len(scores),
                        set_size=len(sets[go]),
                        NES=nes,
                        p_value=pval,
                        q_value=qval,
                        genes=leading,
                    )
                )
            gsea_note = f"Signed log₂ fold-change ranking, {len(scores)} genes and 1,000 gene-set permutations."
    return rows, ora_note, gsea_note


def representative(rows, method):
    eligible = sorted(
        (
            r
            for r in rows
            if r["method"] == method
            and r["q_value"] is not None
            and r["q_value"] <= 0.05
            and r["genes"]
        ),
        key=lambda r: (
            r["q_value"],
            r["p_value"] if r["p_value"] is not None else 1,
            r["go_id"],
        ),
    )
    picked = []
    for row in eligible:
        genes = set(row["genes"])
        if all(
            len(genes & set(r["genes"])) / len(genes.union(r["genes"])) < 0.7
            for r in picked
        ):
            picked.append(row)
        if len(picked) == 5:
            break
    return picked
