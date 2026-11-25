<p align="center">
  <img src="felica_logo.png" alt="FELICA logo" width="420">
</p>

# FELICA

FELICA assigns a cell type to each cluster in a single-cell or single-nucleus RNA-seq marker table. It uses two sources of evidence. A language model proposes cell types from the cluster’s top markers, and Fisher’s exact test identifies cell types whose reference markers are enriched in the cluster. FELICA evaluates the combined candidates and saves both the final annotation and the evidence behind it.

FELICA supports human, mouse, *Arabidopsis thaliana*, *Drosophila melanogaster*, and *Caenorhabditis elegans*.

## Installation and usage

From the directory containing `pyproject.toml`, install FELICA with Python 3.11 or later.

```bash
python -m pip install -e .
felica --help
```

Set `OPENAI_API_KEY` in your shell environment. The default annotation model is `gpt-6.1-sol` with low reasoning effort. The endpoint must support the Responses API and structured outputs. Ontology mapping can also request embeddings for previously unseen names. Use `--model` to select another compatible annotation model.

Run `felica` with the marker table (`--markers`), species (`--species`), tissue (`--tissue`), and output directory (`--out`). Use `--dataset` to specify a dataset name or accept the marker file stem as the default.

## Prepare the marker table

Supply one CSV or TSV per dataset, optionally gzip-compressed, with one row per cluster–gene pair. Include all clusters and the available gene statistics. FELICA uses the full input table to establish the background for enrichment before selecting the top markers for the language model.

| Required column | Meaning |
| --- | --- |
| `cluster` | Cluster identifier within the dataset |
| `gene` | Species-native gene symbol or identifier |
| `avg_log2FC` | Log₂ fold change in the cluster relative to the other cells |
| `pct.1` | Fraction of cells in the cluster expressing the gene, from 0 to 1 |
| `pct.2` | Fraction of cells outside the cluster expressing the gene, from 0 to 1 |
| `p_val_adj` | Adjusted marker *P* value, from 0 to 1 |

Use the exact species argument `Human`, `Mouse`, `Arabidopsis`, `Drosophila`, or `"C. elegans"`. For *Arabidopsis*, AGI locus identifiers are supported. For *Drosophila*, include a `flybase_id` column of FBgn identifiers alongside gene symbols to match the bundled Drosophila Cell Landscape reference.

For a filtered marker table, the union of genes across clusters serves as a proxy for the assayed background. If the table contains the full set of assayed genes, pass `--full-gene-table` to record that distinction in the judgement evidence. For *C. elegans*, the background is also restricted to genes in the bundled reporter and expression panel. Use `--sample-stage` to supply a known developmental stage. It defaults to `unknown`.

## How FELICA selects a label

1. **Select informative markers.** SLG considers genes with adjusted *P* < 0.05, log₂ fold change > 0.25, and `pct.1` > 0.5. It combines the observed marker strength (log₂ fold change multiplied by the difference in detection fractions, then normalized within the cluster) with assessments of cell identity, discrimination among cell types, and nonspecific expression. Gene Ontology biological-process annotations provide gene context when available. Identity and discrimination are scored for every eligible gene. FELICA evaluates nonspecificity in groups of up to five genes and skips additional requests once a group cannot affect any cluster’s top ten.
2. **Build the candidate pool.** The language model receives the species, tissue, and up to ten selected markers and proposes four cell types with rationales. In parallel when configured, a one-sided Fisher’s exact test compares all cluster markers passing the fold-change and adjusted-*P* cutoffs with each reference marker set. FELICA applies Benjamini–Hochberg correction across reference identities within each cluster. It combines the generated candidates with up to three significant Fisher candidates (*q* < 0.05) and merges candidates that map to the same ontology identity. If generated names for one identity differ, the highest individual plausibility score determines the name shown to the judge, with ties resolved by generation order. If there are no significant Fisher hits, FELICA includes the fallback winner in the shortlist.
3. **Judge the evidence.** A single distinct identity resolves directly. For a larger shortlist, the judge receives the candidate identities, species, tissue, developmental stage, measured marker statistics, and reference evidence. The first judgement sees a reproducibly shuffled candidate list. When a second judgement could change the outcome, FELICA presents the candidates in reverse order. Agreement selects the shared identity. An abstention or disagreement selects the fallback winner. A first judgement that already selects the fallback winner also resolves the decision.
4. **Compute the fallback when needed.** The fallback can select from all generated and reference identities. For each identity it combines LLM plausibility (scaled to 0–1) with the min–max normalized Fisher score, −log₁₀(*q*). An identity receives zero for a missing source of evidence. The LLM weight is `0.95 − 0.70 × Fisher reliability`, and Fisher enrichment receives the remaining weight. Reliability depends on enrichment strength, marker overlap, reference coverage, and separation of the leading Fisher hits. FELICA requests individual plausibility scores only while they can affect the winner or the displayed name.

## Outputs and resuming a run

| Output | What to look for |
| --- | --- |
| `report.html` | English HTML report. The default shows one cell-type annotation per cluster. |
| `annotations.tsv` | One row per cluster in input order. `prediction` is the displayed label, `identity` is its canonical identity, and `decision_path` records how it was selected. |
| `clusters/*.json` | Per-cluster evidence, including the selected markers, generated candidates and rationales, Fisher results, ensemble weights, and completed judgements. |
| `run.json` | Model, dataset, species, tissue, stage, background setting, and marker-file checksum. |
| `cache/` | Validated API responses that can be reused when resuming the same run. |

To resume an interrupted run, repeat the command with the same input, annotation settings, and output directory. For an independent replicate, use a fresh output directory. Within a cluster report, `decision.choices` lists the actual selections and `decision.reverse_skip_reason` explains an early decision. `decision.fallback_ranking_complete` indicates whether the full ranking was determined. Genes screened out before noise assessment have score bounds and a null final SLG score.

### Choose the report contents

| Argument | Report contents |
| --- | --- |
| `--report annotation` (default) | Cluster, predicted cell type, and canonical identity. Generating this HTML makes no additional API calls. |
| `--report detailed` | Adds marker functions, pathways, gene roles in completed judgements, and cluster-level GO Biological Process enrichment. |

The report is generated after annotation. To change the report for a completed run, use the same inputs, annotation settings, and output directory with the desired report option. FELICA reads the saved predictions and cluster evidence and replaces `report.html`. The Python `annotate` function accepts `report="annotation"` or `report="detailed"`.

**Marker evidence.** The detailed report retains the original marker ranks and includes the measured genes each completed judgement explicitly cited for each candidate. Genes cited for alternatives are labelled with the candidate name. Species-specific gene records come from UniProtKB, QuickGO, and NCBI Gene. Reactome provides animal pathway associations. Arabidopsis pathways use the official Plant Reactome AGI mapping and pathway records. English summaries use retrieved evidence and the configured annotation model. Expand the source annotations to inspect supporting records and evidence codes. Lookup failures are identified in the report. Successful gene lookups and validated LLM summaries are cached in the run directory. Detailed reports can incur additional API charges.

**Cluster enrichment.** Both analyses use the original marker table and frozen species-specific GO-BP gene sets. ORA uses a one-sided Fisher test for positive markers (log₂FC > 0.25 and adjusted *P* < 0.05) and BH correction across all eligible terms for each cluster. A full table uses the genes tested in that cluster as its background. For a filtered multi-cluster table, the dataset-wide marker union provides an exploratory background. Supply `--report-background FILE` to use a custom tested-gene universe for ORA (one gene ID or symbol per line, no header). A filtered single-cluster table requires an explicit background. This argument affects report ORA only.

Preranked GSEA runs on full tables identified with `--full-gene-table` when the cluster has both positive and negative fold changes. All ranked genes are retained, including GO-unannotated genes. Duplicate gene IDs retain the largest absolute fold change, with source order breaking ties. The analysis uses signed log₂FC, 1,000 gene-set permutations, and a reproducible cluster seed. Both methods test gene sets containing 15–500 genes in their respective universes. The HTML shows up to five terms per method at q ≤ 0.05 after overlap filtering, marks top and judge-cited genes, and links to all tested terms under `report_data/`. Keep that directory with the HTML when sharing a detailed report.

## Parallel execution and measured cost

| Option | Default | What it controls |
| --- | ---: | --- |
| `--cluster-workers` (alias `--workers`) | 1 | Concurrent cluster annotation workflows |
| `--slg-workers` | Cluster worker count | Concurrent marker-scoring requests |
| `--fisher-workers` | 1 | Local CPU workers shared across Fisher calculations |
| `--mapping-workers` | 1 | Concurrent candidate-to-ontology lookups shared across clusters |

The runtime benchmark used 12 cluster workers, 24 marker-scoring workers, four Fisher workers, and four mapping workers. Only the Fisher setting specifies a local CPU budget. Annotation-stage API concurrency is capped at the larger of the cluster and mapping worker counts. FELICA can run Fisher enrichment while marker requests are in flight, reuse identical hypergeometric calculations across the 100 marker perturbations, and load ontology vectors on demand. Each perturbation retains its own multiple-testing correction. On GPT-6.1 Sol, the two judgements share a prompt prefix configured for 30-minute caching. Single-use mapping prompts omit cache-write breakpoints.

In one run on 220 clusters from five datasets with the parallel settings above, FELICA incurred an estimated **US$18.07 in metered API costs (US$0.082 per cluster)** and used **37.4 minutes of active wall time (10.2 seconds per cluster at the observed throughput)**. The datasets ran sequentially on an Intel Xeon 6774P host with GPT-6.1 Sol at low reasoning effort. Timing includes process startup, local computation, API waits, and retries. It excludes idle time before a restart and downstream evaluation.

## Validation and resources

Run the offline tests from the package directory.

```bash
python -m unittest discover -s tests -v
```

The tests cover marker screening, duplicate candidate identities, judgement and fallback decisions, parallel execution, and a marker-table-to-output run with an offline model.

The archived replay recovered the same final identity and displayed label for all 574 benchmark clusters using 758 of the 1,148 possible judgements. It also checked ordered markers, ontology mappings, Fisher statistics and weights, and the inputs to both judgement orders. The release implements the five-species benchmark protocol. The mouse case study evaluated additional tissue-specific postprocessing separately. [Archived replay counts](tests/replay_results.json)

The package includes approximately 758 MiB of species-specific reference markers, GO annotations, ontology terms, and retrieval indexes.

## License

FELICA’s source code is licensed under Apache-2.0. Bundled reference data and ontology resources retain their upstream licenses. [Apache-2.0 license](LICENSE) · [Reference sources and data licenses](DATA_LICENSES.md)
