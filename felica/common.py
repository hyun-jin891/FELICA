import gzip
import hashlib
import json
import os
import re
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from functools import lru_cache
from pathlib import Path

RES = Path(__file__).parent / "resources"
SPECIES = {
    "Human": "human",
    "Mouse": "mouse",
    "Arabidopsis": "Arabidopsis thaliana",
    "Drosophila": "Drosophila melanogaster",
    "C. elegans": "Caenorhabditis elegans",
}
ONTOLOGY = dict(zip(SPECIES, ["cl", "cl", "po", "fbbt", "wbbt"]))


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


@lru_cache(None)
def resource(name):
    with gzip.open(RES / (name + ".json.gz"), "rt", encoding="utf8") as stream:
        return json.load(stream)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf8", delete=False
    )
    tmp = Path(handle.name)
    try:
        with handle as f:
            json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def arab_display(gene, symbols):
    key = str(gene).strip().upper().split(".", 1)[0]
    return (
        symbols.get(key, gene) if re.fullmatch(r"AT[1-5CM]G\d{5}", key, re.I) else gene
    )


def map_with_progress(fn, items, total, workers, description):
    from tqdm import tqdm

    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        yield from tqdm(map(fn, items), total=total, desc=description)
    else:
        source = enumerate(items)
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            tqdm(total=total, desc=description) as progress,
        ):
            pending = {
                pool.submit(fn, item): i for i, item in islice(source, workers * 2)
            }
            ready = {}
            next_index = 0
            try:
                while pending:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        ready[pending.pop(future)] = future.result()
                    for i, item in islice(source, len(finished)):
                        pending[pool.submit(fn, item)] = i
                    progress.update(len(finished))
                    while next_index in ready:
                        yield ready.pop(next_index)
                        next_index += 1
            finally:
                for future in pending:
                    future.cancel()
