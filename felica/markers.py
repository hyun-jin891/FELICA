from collections import defaultdict
from . import prompts
from .common import arab_display, map_with_progress, resource


def marker_bounds(rows, scores):
    ranks = [r["raw_rank"] for r in rows]
    lo, hi = min(ranks), max(ranks)
    for r in rows:
        s = scores[r["gene_key"]]
        z = 1.0 if hi == lo else (r["raw_rank"] - lo) / (hi - lo)
        upper = z + 2 * s["identity"] + 0.5 * s["discrimination"]
        noise = s.get("noise")
        lower = upper - (0.5 if noise is None else 0.5 * noise)
        yield dict(
            r,
            **s,
            noise_measured=noise is not None,
            rank_normalized=z,
            slg_upper_bound=(upper if noise is None else lower) / 4,
            slg_lower_bound=lower / 4,
            slg_score=None if noise is None else lower / 4,
        )


def rank_genes(rows, scores, species):
    values = list(marker_bounds(rows, scores))
    measured = [r for r in values if r["noise_measured"]]
    measured.sort(
        key=lambda r: (
            -r["slg_score"],
            -r["raw_rank"],
            r["gene"].casefold() if species == "Arabidopsis" else r["gene"],
        )
    )
    omitted = [r for r in values if not r["noise_measured"]]
    k = min(10, len(rows))
    if len(measured) < k or any(
        r["slg_upper_bound"] >= measured[k - 1]["slg_score"] for r in omitted
    ):
        raise ValueError("Unmeasured noise could affect the selected markers")
    return measured + omitted, list(dict.fromkeys(r["gene"] for r in measured[:k]))


def prepare(table, species):
    eligible = table[
        (table.p_val_adj < 0.05) & (table["pct.1"] > 0.5) & (table.avg_log2FC > 0.25)
    ].copy()
    eligible["raw_rank"] = eligible.avg_log2FC * (eligible["pct.1"] - eligible["pct.2"])
    eligible["symbol_key"] = (
        eligible.gene.str.casefold()
        if species in ("Drosophila", "C. elegans")
        else eligible.gene
    )
    eligible = eligible.sort_values(
        "raw_rank", ascending=False, kind="stable"
    ).drop_duplicates(["cluster", "symbol_key"])
    missing = set(table.cluster) - set(eligible.cluster)
    if missing:
        raise ValueError(f"No eligible SLG markers in clusters {sorted(missing)}")
    contexts = resource(species + "_bp")
    arab = resource("arab_aliases")["display"] if species == "Arabidopsis" else {}
    records = defaultdict(list)
    unique = {}
    gene_bp = defaultdict(set)
    for r in eligible.itertuples():
        display = arab_display(r.gene, arab) if arab else r.gene
        key = display.casefold()
        unique.setdefault(key, display)
        records[r.cluster].append(
            dict(original_gene=r.gene, gene=display, gene_key=key, raw_rank=r.raw_rank)
        )
        if arab:
            for alias in (
                display.casefold(),
                display.upper(),
                r.gene.upper(),
                r.gene.casefold(),
            ):
                if alias in contexts:
                    gene_bp[key].update(contexts[alias].split("; "))
    if arab:
        contexts = {k: "; ".join(sorted(v)) for k, v in gene_bp.items()}
    return records, sorted(unique.values()), contexts


def select(table, species, species_name, tissue, api, workers=1):
    records, names, contexts = prepare(table, species)
    def ask(stage, batch):
        fn = prompts.pair_messages if stage == "pair" else prompts.noise_messages
        body = api.body(
            fn(species_name, tissue, batch, "gobp", contexts, {}, False)
        )

        def validate(result):
            entries = {k.casefold(): v for k, v in result.items()}
            for gene in batch:
                item = entries[gene.casefold()]
                values = (
                    [item["identity"], item["discrimination"]]
                    if stage == "pair"
                    else [item]
                )
                if not all(type(v) in (float, int) and 0 <= v <= 1 for v in values):
                    raise ValueError("Invalid SLG score for " + gene)

        result = api.ask(stage, body, validate)
        entries = {k.casefold(): v for k, v in result.items()}
        return {gene.casefold(): entries[gene.casefold()] for gene in batch}

    return select_prepared(records,names,species,ask,workers)


def select_prepared(records,names,species,ask,workers=1):
    batches=[names[i:i+5] for i in range(0,len(names),5)]
    scores=defaultdict(dict)

    def request(stage,chosen):
        for result in map_with_progress(
            lambda batch: ask(stage,batch), chosen, len(chosen), workers, "SLG " + stage
        ):
            for gene, v in result.items():
                scores[gene].update(
                    {"identity": v["identity"], "discrimination": v["discrimination"]}
                    if stage == "pair"
                    else {"noise": v}
                )

    request("pair", batches)
    probe = set()
    for rows in records.values():
        ordered = sorted(
            marker_bounds(rows, scores),
            key=lambda r: (
                -r["slg_upper_bound"],
                -r["raw_rank"],
                r["gene_key"],
                r["original_gene"],
            ),
        )
        probe.update(r["gene_key"] for r in ordered[:10])
    first = [batch for batch in batches if any(g.casefold() in probe for g in batch)]
    request("noise", first)

    needed = set()
    for rows in records.values():
        bounds = list(marker_bounds(rows, scores))
        threshold = sorted((r["slg_lower_bound"] for r in bounds), reverse=True)[:10][
            -1
        ]
        needed.update(
            r["gene_key"]
            for r in bounds
            if not r["noise_measured"] and r["slg_upper_bound"] >= threshold - 2.5e-13
        )
    remaining = [
        batch for batch in batches if any(g.casefold() in needed for g in batch)
    ]
    request("noise", remaining)
    return {
        cluster: rank_genes(rows, scores, species) for cluster, rows in records.items()
    }
