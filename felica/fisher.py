from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse, stats
from .common import ONTOLOGY, digest, resource

EPS = 1e-12


def enrich_cluster(species, unit, background, query, policy, perturbation_workers=1):
    return enrich(
        species,
        unit,
        background,
        query,
        resource(species)["edges"],
        resource(ONTOLOGY[species] + "_terms"),
        policy,
        perturbation_workers=perturbation_workers,
    )


def bh_rows(logp):
    """Vectorized BH over every identity, separately for each perturbation."""
    order = np.argsort(logp, axis=1, kind="stable")
    m = logp.shape[1]
    sorted_p = np.take_along_axis(logp, order, axis=1)
    adjusted = np.minimum(
        0,
        np.minimum.accumulate(
            (sorted_p + np.log(m / np.arange(1, m + 1)))[..., ::-1], axis=1
        )[..., ::-1],
    )
    out = np.empty_like(logp)
    np.put_along_axis(out, order, adjusted, axis=1)
    return out


def log_pvalues(a, N, K, n):
    p = stats.hypergeom.sf(a - 1, N, K, n)
    out = np.zeros(np.shape(p), dtype=float)
    positive = p > 0
    out[positive] = np.log(p[positive])
    if not positive.all():
        missed = ~positive
        aa, kk, nn = np.broadcast_arrays(a, K, n)
        out[missed] = stats.hypergeom.logsf(aa[missed] - 1, N, kk[missed], nn[missed])
    if not np.isfinite(out).all():
        raise ValueError("Non-finite hypergeometric log probability")
    return out


def formula(t1, t2, a1, covered, n):
    enrichment = min(1.0, max(0.0, t1) / 3.0)
    overlap = min(1.0, max(0.0, a1) / 10.0)
    coverage = covered / n if n else 0.0
    separation = float(np.clip((t1 - t2) / (t1 + EPS), 0.0, 1.0))
    significant = bool(t1 > -np.log10(0.05))
    support = enrichment * overlap * coverage * (0.5 + 0.5 * separation)
    reliability = float(support**0.25) if significant else 0.0
    return dict(
        E=enrichment,
        O=overlap,
        C=coverage,
        D=separation,
        significant=significant,
        R_fisher=reliability,
        llm_weight=0.95 - 0.70 * reliability,
    )


def perturbation_log_pvalues(hits, N, sizes, totals, workers):
    # N is fixed in this dataset. Equal (overlap, set size, query size) triples
    # have the same tail probability, including across different perturbations.
    triples = np.stack(
        np.broadcast_arrays(hits, sizes[None, :], totals[:, None]), axis=-1
    )
    distinct, inverse = np.unique(triples.reshape(-1, 3), axis=0, return_inverse=True)

    def tails(rows):
        overlaps, set_sizes, query_sizes = rows.T
        return log_pvalues(overlaps, N, set_sizes, query_sizes)

    workers = min(workers, len(distinct))
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            probabilities = np.concatenate(
                list(pool.map(tails, np.array_split(distinct, workers)))
            )
    else:
        probabilities = tails(distinct)
    return probabilities[inverse].reshape(hits.shape)


def marker_drop(species, unit, overlaps, sizes, N, n, top, workers=1):
    """Recompute Fisher/BH after independent marker thinning, including non-reference genes."""
    genes = sorted(set().union(*overlaps))
    rng = np.random.default_rng(int(digest([20261110, species, unit])[:16], 16))
    retained = rng.random((100, len(genes))) < 0.8
    totals = retained.sum(axis=1) + rng.binomial(n - len(genes), 0.8, size=100)
    lookup = {g: i for i, g in enumerate(genes)}
    row = []
    col = []
    for i, hits in enumerate(overlaps):
        for gene in hits:
            row.append(i)
            col.append(lookup[gene])
    incidence = sparse.csr_matrix(
        (np.ones(len(row), dtype=int), (row, col)), shape=(len(sizes), len(genes))
    )
    hits = (incidence @ retained.T.astype(int)).T
    values = -bh_rows(
        perturbation_log_pvalues(hits, N, sizes, totals, workers)
    ) / np.log(10)
    best = values.max(axis=1)
    ties = np.isclose(values, best[:, None], rtol=0, atol=1e-10)
    good = best > -np.log10(0.05)
    return dict(
        marker_drop_stability=float(((ties[:, top] / ties.sum(axis=1)) * good).mean()),
        perturbations=100.0,
        significant_perturbations=float(good.sum()),
        unambiguous_top1_repeats=float(
            (ties[:, top] & (ties.sum(axis=1) == 1) & good).sum()
        ),
    )


def enrich(
    species,
    unit,
    background,
    full_query,
    reference,
    terms,
    policy,
    *,
    perturbation_workers=1,
):
    """Use a single dataset universe, or its verified assay-panel intersection for worm."""
    ids = sorted(reference)
    sets = [frozenset(reference[i]).intersection(background) for i in ids]
    query = background & full_query
    N, n = len(background), len(query)
    hits = [s & query for s in sets]
    a = np.array(list(map(len, hits)), dtype=int)
    K = np.array(list(map(len, sets)), dtype=int)
    logp = log_pvalues(a, N, K, n) if n else np.zeros(len(ids))
    logq = bh_rows(logp[None, :])[0]
    signal = -logq / np.log(10)
    span = np.ptp(signal)
    normalized = (signal - signal.min()) / span if span else np.zeros(len(ids))
    order = np.argsort(-signal, kind="stable")
    top = order[0]
    second = next((i for i in order if sets[i] != sets[top]), top)
    covered = len(set().union(*hits))
    weights = formula(
        float(signal[top]), float(signal[second]), int(a[top]), covered, n
    )
    stability = dict(
        marker_drop_stability=0.0,
        perturbations=None,
        significant_perturbations=None,
        unambiguous_top1_repeats=None,
    )
    if weights["significant"]:
        stability = marker_drop(species, unit, hits, K, N, n, top, perturbation_workers)
    sample = dict(
        background_policy=policy,
        background_genes=float(N),
        full_significant_query_genes=float(len(full_query)),
        fisher_query_genes=float(n),
        query_genes_outside_panel=float(len(full_query - query))
        if species == "C. elegans"
        else None,
        query_genes_covered_by_any_reference=covered,
        total_reference_types=len(ids),
        significant_reference_types=int((logq < np.log(0.05)).sum()),
        top_fisher_identity=ids[top],
        top_two_normalized_gap=float(
            normalized[top] - normalized[order[min(len(ids) - 1, 1)]]
        ),
        keep_probability=0.8,
        **stability,
    )
    result = []
    for j, ident in enumerate(ids):
        count = int(a[j])
        size = int(K[j])
        result.append(
            dict(
                candidate_identity=ident,
                pred=" & ".join(terms[i]["label"] for i in ident[4:].split(";")),
                pred_ids=ident[4:],
                fisher_present=True,
                overlap_genes=";".join(sorted(hits[j])),
                N=N,
                n=n,
                K=size,
                overlap=count,
                p_adj=float(np.exp(logq[j])),
                neg_log10_padj=float(signal[j]),
                fisher_score=float(normalized[j]),
                odds_ratio_corrected=None
                if species == "C. elegans"
                else (count + 0.5)
                * (N - n - size + count + 0.5)
                / ((n - count + 0.5) * (size - count + 0.5)),
            )
        )
    return result, weights, sample
