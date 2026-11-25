# Bundled resources

The Apache-2.0 license covers the FELICA code. The bundled reference data, terminology and derived indexes retain their upstream terms. The per-species resource files store gene-to-profile links and a source catalog with the original labels, accessions or publication identifiers, when available.

The optional detailed HTML report uses a separate frozen GO Biological Process library for each species. These files derive from the GO Consortium GAF releases (human GOA, mouse MGI/GOA, Arabidopsis GOA, FlyBase and WormBase) and the GO ontology. Positive annotations propagate through is_a and part_of relationships. The benchmark library excludes negated annotations, ND evidence, obsolete terms, the BP root and direct benchmark-publication references. Each packaged library records the input GAF and gene-set archive SHA-256 checksums. The Arabidopsis pathway index contains the Arabidopsis entries in Gramene’s Ensembl2PlantReactome mapping and records its source URL and checksum. Live gene evidence links to the underlying database records in the report. [GO data license and attribution](https://geneontology.org/docs/go-citation-policy/) · [Plant Reactome release files](https://plantreactome.gramene.org/download/current/)

| Species | Reference used in Fisher enrichment | Canonical identities |
| --- | --- | ---: |
| Human | Source-filtered CellMarker sequencing records and singleCellBase | 725 |
| Mouse | Source-filtered CellMarker sequencing records and singleCellBase | 743 |
| Arabidopsis | Source-filtered singleCellBase and native study marker profiles collected through scPlantDB. The catalog records the individual study accessions. | 51 |
| Drosophila | Drosophila Cell Landscape, D11 only, reprocessed from the original collection. D11 means 11 days after egg laying. Independence remains conditional because the early raw-read linkage and final annotation provenance are unresolved. | 26 |
| C. elegans | Combined verified panel using Packer original-only profiles, independently corroborated Lorenzo positives and Reilly reporter evidence, with NSM excluded. Enrichment is conditional on the assayed panel. The archived judgement evidence omits a corrected odds ratio for worm, which the release preserves. | 135 |

For the human, mouse and plant reference collections, see [CellMarker 2.0](https://pmc.ncbi.nlm.nih.gov/articles/PMC9825416/), [singleCellBase](https://doi.org/10.1186/s40364-023-00523-3), and [scPlantDB](https://academic.oup.com/nar/article/52/D1/D1629/7252671). The research repository records CC-BY-4.0 for CellMarker 2.0, CC0 for singleCellBase and CC-BY-NC-4.0 for scPlantDB. For DCL see the [source study](https://doi.org/10.1093/nar/gkac633).

The SLG context files contain biological-process names derived from gene annotations. The ontology resources retain term identifiers, names, definitions, synonyms and graph relationships. Per-ontology embedding shards support retrieval for previously unseen candidate names. The bundled name lookup records mappings from a species, tissue and label, or a historical ontology and label, to term IDs. [Gene Ontology](https://geneontology.org/) · [Cell Ontology](https://obofoundry.org/ontology/cl.html) · [Plant Ontology](https://obofoundry.org/ontology/po.html) · [Fly anatomy](https://obofoundry.org/ontology/fbbt.html) · [C. elegans anatomy](https://obofoundry.org/ontology/wbbt.html)
