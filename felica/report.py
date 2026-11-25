"""Render an annotation-only or evidence-rich report after predictions are finalized."""

from collections import defaultdict
from contextlib import contextmanager
import csv
from html import escape
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .common import digest
from tqdm import tqdm


@contextmanager
def atomic_text(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=target.parent, delete=False
    )
    try:
        with tmp:
            yield tmp
        Path(tmp.name).replace(target)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def e(value):
    return escape(str(value), quote=True)


def table_html(columns, rows):
    header = "".join(f'<th scope="col">{e(k)}</th>' for k in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def report_genes(record, sub, library):
    """Associate only explicitly cited, measured genes with the candidate that used them."""
    from .pipeline import canonical_gene

    ids = defaultdict(set)
    for row in sub.itertuples(index=False):
        key = canonical_gene(
            record["species"], row.gene, getattr(row, "flybase_id", "")
        )
        ids[key].add(row.report_gene)
        ids[row.gene.casefold()].add(row.report_gene)
    for row in record["slg"]:
        ids[row["gene"].casefold()].update(ids[row["original_gene"].casefold()])

    def resolve(token):
        known = ids.get(token.casefold(), set())
        if len(known) > 1:
            return "ambiguous:" + token
        return next(iter(known)) if known else library.resolve(token)

    roles = defaultdict(list)
    for rank, marker in enumerate(record["markers"], 1):
        roles[resolve(marker)].append(f"Top {rank} · {marker}")
    cited = []
    for n, judgement in enumerate(record["judgements"], 1):
        for assessment in judgement["candidate_assessments"]:
            candidate = record["judgement_candidates"][assessment["candidate_id"]]
            selected = candidate["identity"] == record["identity"]
            for marker in assessment["supporting_genes"]:
                cited.append((not selected, n, candidate["label"], marker))
    for other, n, label, marker in sorted(cited):
        roles[resolve(marker)].append(
            f"Judgement {n} · {'alternative' if other else 'final identity'} · {label}"
        )
    return roles


def source_cells(info):
    links = {}
    for fact in info["facts"]:
        links[fact["url"]] = fact.get("id") or fact["source"]
    processes = []
    for fact in info["facts"]:
        if fact["kind"] in ("Biological Process", "Molecular Function"):
            processes.append(
                f"{e(fact['text'])} ({e(fact.get('evidence') or 'unspecified')})"
            )
    pathway_rows = [
        f'<a href="{e(p["url"])}">{e(p["text"])}</a> · {e(p["evidence"])}'
        for p in info["pathways"]
    ]
    for fact in info["facts"]:
        if fact["kind"] == "Pathway":
            pathway_rows.append(
                f'<a href="{e(fact["url"])}">{e(fact["text"])}</a> · UniProtKB'
            )

    def entries(lines, fallback):
        if not lines:
            return fallback
        rest = (
            ("<details><summary>More</summary>" + "<br>".join(lines[3:]) + "</details>")
            if len(lines) > 3
            else ""
        )
        return "<br>".join(lines[:3]) + rest

    unavailable = ", ".join(info["errors"])
    info_html = e(info["summary"])
    if unavailable:
        info_html += f"<small>Source unavailable: {e(unavailable)}</small>"
    refs = [f'<a href="{e(url)}">{e(label)}</a>' for url, label in links.items()]
    source_notes = []
    for fact in info["facts"]:
        evidence = fact.get("evidence") or ""
        if isinstance(evidence, list):
            evidence = ", ".join(evidence)
        extra = " · ".join(e(x) for x in (evidence, fact.get("reference")) if x)
        source_notes.append(
            f'<li><a href="{e(fact["url"])}">{e(fact["source"])}</a> · {e(fact["text"])} {extra}</li>'
        )
    if source_notes:
        info_html += (
            "<details><summary>Source annotations</summary><ul>"
            + "".join(source_notes)
            + "</ul></details>"
        )
    return [
        info_html,
        entries(processes, "No GO term retrieved."),
        entries(
            pathway_rows,
            "Pathway lookup incomplete."
            if set(info["errors"]) & {"Reactome", "Plant Reactome", "UniProtKB"}
            else "No pathway annotation retrieved.",
        ),
        entries(refs, "—"),
    ]


def enrichment_section(record, sub, library, universe, scope, full, roles, out):
    from .report_enrichment import FIELDS, analyze, representative

    rows, ora, gsea = analyze(
        sub, library, universe, scope, full, [record["species"], record["unit"]]
    )
    # Include the background in the asset key, so reports with different options have separate tables.
    sid = digest([record["unit"], scope, full, sub.attrs["universe_key"]])[:20]
    rel = f"report_data/{sid}.tsv"
    with atomic_text(out / rel) as fp:
        writer = csv.DictWriter(fp, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                r | {"genes": "; ".join(library.label(g) for g in r["genes"])}
            )
    known = sum(isinstance(g, int) for g in set(sub.report_gene))
    pieces = [
        "<h3>Cluster functional enrichment</h3>",
        f"<p>GO Biological Process · {e(library.source)} · "
        f"{known}/{sub.report_gene.nunique()} cluster gene IDs resolved in the GO library · "
        f'{len(universe)} background genes · <a href="{rel}">Download all tested terms (TSV)</a></p>',
    ]
    for method, note in (("ORA", ora), ("GSEA", gsea)):
        pieces.append(f"<h4>{method}</h4><p>{e(note)}</p>")
        picked = representative(rows, method)
        if not picked:
            if any(r["method"] == method for r in rows):
                pieces.append("<p>No term met the display threshold (q ≤ 0.05).</p>")
            continue
        display = []
        for r in picked:
            shown = []
            for gene in r["genes"]:
                role = roles.get(gene, [])
                badges = []
                if any(x.startswith("Top ") for x in role):
                    badges.append("top marker")
                if any(x.startswith("Judgement ") for x in role):
                    badges.append("judge-cited")
                shown.append(
                    e(library.label(gene))
                    + (f" <em>{', '.join(badges)}</em>" if badges else "")
                )
            metric = (
                f"{r['fold_enrichment']:.2f}× · {r['overlap']}/{r['query_size']}"
                if method == "ORA"
                else (f"{r['NES']:+.2f}" if r.get("NES") is not None else "Unavailable")
            )
            display.append(
                [
                    f'<a href="https://www.ebi.ac.uk/QuickGO/term/{e(r["go_id"])}">{e(r["term"])}</a>',
                    metric,
                    f"{r['q_value']:.3g}",
                    ", ".join(shown),
                ]
            )
        pieces.append(
            table_html(
                [
                    "GO term",
                    "Fold enrichment · overlap/query" if method == "ORA" else "NES",
                    "BH-adjusted P" if method == "ORA" else "GSEA FDR q",
                    "Overlapping genes" if method == "ORA" else "Leading-edge genes",
                ],
                display,
            )
        )
    return "".join(pieces)


CSS = """
:root{font-family:system-ui,sans-serif;color:#253541;background:#f4f6f8}
body{margin:0}main{max-width:82rem;margin:auto;padding:2rem 3vw 5rem}
h1,h2,h3,h4{color:#203f52}h2{margin-top:2rem}h3{margin-top:1.6rem}
.scroll{overflow-x:auto}table{border-collapse:collapse;background:white;width:100%;font-size:.91rem}
th,td{text-align:left;vertical-align:top;padding:.65rem .8rem;border-bottom:1px solid #d6dfe3}
th{background:#e3ecf0}a{color:#145e80}p,small{line-height:1.5}small{display:block;color:#4b5963}
details.cluster{background:white;border:1px solid #cbd8de;margin:.6rem 0;padding:.85rem}
summary{cursor:pointer}em{font-size:.78rem;color:#28566e}a:focus,summary:focus{outline:2px solid #146f9c}
"""


def write_report(
    out,
    records,
    table,
    species,
    tissue,
    dataset,
    api,
    *,
    mode="annotation",
    full=False,
    background_path=None,
):
    if mode not in ("annotation", "detailed"):
        raise ValueError("report must be annotation or detailed")
    detailed = mode == "detailed"
    ids = [digest([species, row["unit"]])[:20] for row in records]
    title = "FELICA annotation report"
    with atomic_text(out / "report.html") as fp:
        fp.write(
            f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{CSS}</style></head><body><main><h1>{title}</h1>'
        )
        fp.write(
            f"<p>{e(dataset)} · {e(species)} · {e(tissue)} · {len(records)} clusters</p>"
        )
        summary = []
        for row, sid in zip(records, ids):
            cluster = e(row["cluster"])
            summary.append(
                [
                    f'<a href="#c{sid}">{cluster}</a>' if detailed else cluster,
                    e(row["prediction"]),
                    e(row["identity"]),
                ]
            )
        fp.write(table_html(["Cluster", "Cell type", "Canonical identity"], summary))
        if detailed:
            from .report_enrichment import GeneLibrary
            from .report_sources import GeneSources

            library = GeneLibrary(species)
            table = table.assign(report_gene=library.map_table(table))
            dataset_bg = set(table.report_gene)
            supplied = None
            if background_path:
                supplied = {
                    library.resolve(g.strip())
                    for g in Path(background_path).read_text().splitlines()
                    if g.strip()
                }
                if not supplied:
                    raise ValueError("Empty report background")
            fp.write(
                "<h2>Cluster evidence</h2><p>Gene summaries describe database annotations. ORA uses markers with log₂FC &gt; 0.25 and adjusted P &lt; 0.05. "
                "GO sets contain 15–500 genes in the analysis universe. Up to five terms with q ≤ 0.05 per analysis are shown after overlap filtering. "
                "A GSEA q of zero is a permutation estimate. Pathway membership and enrichment do not establish pathway activity.</p>"
            )
            client = GeneSources(out, species, api)
            seen = {}
            groups = table.groupby("cluster", sort=False)
            # Dataset-wide backgrounds are identical across all cluster reports.
            common_bg = supplied if supplied is not None else dataset_bg
            common_key = digest(sorted(str(g) for g in common_bg))
            try:
                for row, sid in tqdm(
                    zip(records, ids),
                    total=len(records),
                    desc="Writing cluster evidence",
                ):
                    record = json.loads((out / "clusters" / f"{sid}.json").read_text())
                    sub = groups.get_group(record["cluster"]).copy()
                    roles = report_genes(record, sub, library)
                    entries = []
                    for gene, tags in roles.items():
                        if isinstance(gene, str) and gene.startswith("ambiguous:"):
                            entries.append(
                                [
                                    e(gene[10:]),
                                    "<br>".join(map(e, tags)),
                                    "Ambiguous gene identifier.",
                                    "—",
                                    "—",
                                    "—",
                                ]
                            )
                            continue
                        if gene not in seen:
                            symbol = library.label(gene)
                            stable = (
                                library.genes[gene][0]
                                if isinstance(gene, int)
                                else None
                            )
                            if (
                                isinstance(gene, str)
                                and library.aliases.get(
                                    symbol, library.folded.get(symbol.casefold())
                                )
                                == -1
                            ):
                                seen[gene] = [
                                    "Ambiguous gene identifier.",
                                    "—",
                                    "—",
                                    "—",
                                ]
                            else:
                                seen[gene] = source_cells(
                                    client.describe(symbol, stable)
                                )
                        entries.append(
                            [
                                e(library.label(gene)),
                                "<br>".join(map(e, tags)),
                                *seen[gene],
                            ]
                        )
                    fp.write(
                        f'<details class="cluster" id="c{sid}"><summary>Cluster {e(row["cluster"])} · {e(row["prediction"])}</summary>'
                    )
                    fp.write(
                        f"<p>Decision: {e(row['decision_path'])}</p><h3>Marker functions and pathways</h3>"
                    )
                    fp.write(
                        table_html(
                            [
                                "Gene",
                                "Role in this cluster",
                                "Function summary",
                                "GO process or function",
                                "Pathways",
                                "Sources",
                            ],
                            entries,
                        )
                    )
                    if supplied is not None:
                        bg, scope = supplied, "user-supplied tested-gene background"
                    elif full:
                        bg, scope = (
                            set(sub.report_gene),
                            "all genes tested in this cluster",
                        )
                    else:
                        bg, scope = (
                            dataset_bg,
                            "dataset-wide marker union (exploratory proxy)"
                            if len(groups) > 1
                            else None,
                        )
                    sub.attrs["universe_key"] = (
                        common_key
                        if bg is common_bg
                        else digest(sorted(str(g) for g in bg))
                    )
                    fp.write(
                        enrichment_section(
                            record, sub, library, bg, scope, full, roles, out
                        )
                    )
                    fp.write("</details>")
            finally:
                client.session.close()
        fp.write("</main></body></html>")
