"""Cut the DBpedia dump down to the lines extract_subkg.py can read.

Compat helper (not in the upstream recipe). extract_kg.py loads the whole
mappingbased-objects dump into a dict (several GB of RAM). The
<dataset>/extract_subkg.py that follows walks 2 hops from the dataset's
seed movies, so it only reads kg[h] for h in seeds (hop 0) and for h in
the tails of those seeds (hop 1).

This script keeps exactly those lines, in file order, so that
extract_kg.py run on its output gives the same kg[h] for every h the
walk reads. It applies extract_kg.load_kg's line filter first:
- 4 tokens ending in ".";
- "ontology" in the relation;
- "dbpedia" in the head and in the tail.

The sub-KG is therefore the same as with the full dump. Two passes over
the dump (.ttl, or .ttl.bz2 decompressed on the fly).

Usage:
    python prefilter_kg.py --dataset inspired --data-dir ../inspired \
        --dump mappingbased-objects_lang=en.ttl.bz2 --out filtered.ttl
"""
import argparse
import bz2
import json
import sys


def parse(line):
    # extract_kg.load_kg's filter, verbatim in effect.
    tuples = line.strip().split()
    if tuples is not None and len(tuples) == 4 and tuples[-1] == ".":
        h, r, t = tuples[:3]
        if "ontology" in r and "dbpedia" in h and "dbpedia" in t:
            return h, r, t
    return None


def open_dump(path):
    # The dump as text lines; a .bz2 path is decompressed on the fly.
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def seeds_inspired(data_dir):
    # inspired/extract_subkg.py get_item_set: every turn's movie_link.
    seeds = set()
    for name in ("test.jsonl", "dev.jsonl", "train.jsonl"):
        with open(f"{data_dir}/{name}", encoding="utf-8") as f:
            for line in f:
                for turn in json.loads(line):
                    seeds.update(turn["movie_link"])
    return seeds


def seeds_redial(data_dir):
    # redial/extract_subkg.py get_item_set: every message's movie list.
    seeds = set()
    for name in ("test_data_dbpedia_raw.jsonl", "valid_data_dbpedia_raw.jsonl", "train_data_dbpedia_raw.jsonl"):
        with open(f"{data_dir}/{name}", encoding="utf-8") as f:
            for line in f:
                for message in json.loads(line)["messages"]:
                    seeds.update(message["movie"])
    return seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("inspired", "redial"), required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--dump", required=True, help="the .ttl dump, or the .ttl.bz2 as downloaded")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    seeds = (seeds_inspired if args.dataset == "inspired" else seeds_redial)(args.data_dir)
    hop1 = set()
    with open_dump(args.dump) as f:
        for line in f:
            triple = parse(line)
            if triple is not None and triple[0] in seeds:
                hop1.add(triple[2])
    heads = seeds | hop1
    kept = 0
    with open_dump(args.dump) as f, open(args.out, "w", encoding="utf-8") as out:
        for line in f:
            triple = parse(line)
            if triple is not None and triple[0] in heads:
                out.write(line)
                kept += 1
    print(f"seeds {len(seeds)}, hop-1 tails {len(hop1)}, kept lines {kept}", file=sys.stderr)


if __name__ == "__main__":
    main()
