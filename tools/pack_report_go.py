"""Package the frozen five-species GO-BP collections and their gene identifiers."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

TAXA = {
    "Human": 9606,
    "Mouse": 10090,
    "Arabidopsis": 3702,
    "Drosophila": 7227,
    "C. elegans": 6239,
}


def pack(species, taxon, libraries, gaf_dir, out):
    slug = species.lower().replace(".", "").replace(" ", "_")
    archive = libraries / f"{slug}.json.gz"
    with gzip.open(archive, "rt") as fp:
        old = json.load(fp)
    audit = json.loads((libraries / f"{slug}_source_audit.json").read_text())
    gaf = gaf_dir / Path(audit["source"]).name
    assert hashlib.sha256(gaf.read_bytes()).hexdigest() == audit["sha256"]
    keys = sorted(old["display"])
    index = {key: i for i, key in enumerate(keys)}
    identifiers = defaultdict(set)
    synonyms = defaultdict(set)
    records = [[None, old["display"][key]] for key in keys]
    with gzip.open(gaf, "rt") as fp:
        for line in fp:
            if line.startswith("!"):
                continue
            db, stable, symbol, qualifier, _, _, _, _, _, _, names, _, taxa, *_ = (
                line.rstrip("\n").split("\t")
            )
            if taxa.split("|")[0] != f"taxon:{taxon}" or "NOT" in qualifier.split("|"):
                continue
            key = (
                species.upper().replace(" ", "_")
                + "|"
                + (symbol if species == "Human" else stable).upper()
            )
            if key not in index:
                continue
            i = index[key]
            records[i][0] = symbol if species == "Human" else stable
            for token in (stable, symbol):
                if token:
                    identifiers[token].add(i)
            for token in names.split("|"):
                if token:
                    synonyms[token].add(i)
    aliases = {
        k: (next(iter(v)) if len(v) == 1 else -1)
        for k, v in (synonyms | identifiers).items()
    }
    terms = {
        tid: [old["terms"][tid]["name"], [index[g] for g in genes]]
        for tid, genes in old["gene_sets"].items()
    }
    obj = dict(
        taxon=taxon,
        genes=records,
        aliases=aliases,
        terms=terms,
        source=gaf.name,
        gaf_sha256=audit["sha256"],
        gene_sets_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )
    with gzip.GzipFile(
        filename=str(out / f"{species}_report_go.json.gz"), mode="wb", mtime=0
    ) as fp:
        fp.write(json.dumps(obj, separators=(",", ":")).encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ["libraries", "gaf-dir", "out"]:
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument(
        "--plant-mapping", type=Path, help="Official Ensembl2PlantReactome.txt export"
    )
    args = p.parse_args()
    for sp, tax in TAXA.items():
        pack(sp, tax, args.libraries, args.gaf_dir, args.out)

    if args.plant_mapping:
        members = defaultdict(set)
        for line in args.plant_mapping.read_text().splitlines():
            agi, identifier, _, name, evidence, organism = line.split("\t")
            if organism == "Arabidopsis thaliana":
                members[agi.split(".")[0]].add(
                    (
                        identifier,
                        name,
                        {
                            "none": "Evidence unspecified",
                            "IEA": "Electronic annotation (IEA)",
                        }.get(evidence, evidence),
                    )
                )
        source = "https://plantreactome.gramene.org/download/current/Ensembl2PlantReactome.txt"
        obj = dict(
            source=source,
            sha256=hashlib.sha256(args.plant_mapping.read_bytes()).hexdigest(),
            genes={k: sorted(v) for k, v in members.items()},
        )
        with gzip.GzipFile(
            filename=str(args.out / "plant_report_pathways.json.gz"), mode="wb", mtime=0
        ) as fp:
            fp.write(json.dumps(obj, separators=(",", ":")).encode())
