#!/usr/bin/env bash
# data/dbpedia/build_inspired.sh <dump.ttl.bz2> [redial-check]
#
# Builds INSPIRED's KG and processed data with the fork's own scripts:
#   data/dbpedia/extract_kg.py, then data/inspired/extract_subkg.py and
#   remove_entity.py, then src/data/inspired/process.py (pre variant)
#   and process_mask.py (recommendation variant).
#
# Each script runs in its own folder of a scratch copy. The README's
# "cd data" form does not line up with the scripts' relative paths
# ('../dbpedia/kg.pkl', 'entity2id.json').
#
# The dump is the 2021.09.01 file the README links, checked against
# DBpedia Databus's sha256. data/dbpedia/prefilter_kg.py first cuts it to
# the lines the 2-hop walk reads, so extract_kg.py fits in memory; the
# sub-KG is the same. PYTHONHASHSEED=0 fixes the set order behind
# entity2id's ids. Python 3.10 + tqdm 4.66.1 via uv, as story 1.4.
#
# Writes (refusing if data/inspired is already sealed or inspired_pre exists):
#   data/inspired/      + the KG (dbpedia_subkg, entity2id, relation2id), the
#                       *_data_dbpedia.jsonl files and the recommendation
#                       variant (*_data_processed.jsonl, item_ids.json), then
#                       MANIFEST.sha256 over every file in the folder
#   data/inspired_pre/  the pre variant (3 split files + item_ids.json), sealed
#
# "redial-check" instead rebuilds ReDial's sub-KG from the same dump in a
# scratch folder and compares its entity, relation and edge sets with the
# committed data/redial files. Ids are not compared: the authors' ids
# come from an unknown hash seed.
set -euo pipefail
SHA=03534db8234f699d998dcca775154691f558f1a139c0c43b7f0e9fe325cbe47a
[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: data/dbpedia/build_inspired.sh <dump.ttl.bz2> [redial-check]" >&2; exit 2; }
dump=$(realpath "$1")
mode=${2:-inspired}
repo=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
cd "$repo"
py=(uv run --isolated --no-project --python 3.10 --with tqdm==4.66.1 python)
export PYTHONHASHSEED=0
echo "$SHA  $dump" | sha256sum -c --quiet
echo "commit $(git rev-parse HEAD), dump sha256 OK, PYTHONHASHSEED=0"
work=$(mktemp -d -p "${TMPDIR:-/tmp}" inspired-build.XXXXXX)
echo "scratch folder (small; kept for inspection): $work"
mkdir -p "$work/data/dbpedia"
cp data/dbpedia/extract_kg.py "$work/data/dbpedia/"

if [[ $mode == redial-check ]]; then
  mkdir -p "$work/data/redial"
  cp data/redial/{extract_subkg.py,relation_set.json} data/redial/*_data_dbpedia_raw.jsonl "$work/data/redial/"
  "${py[@]}" data/dbpedia/prefilter_kg.py --dataset redial --data-dir data/redial --dump "$dump" \
    --out "$work/data/dbpedia/mappingbased-objects_lang=en_202112.ttl"
  (cd "$work/data/dbpedia" && "${py[@]}" extract_kg.py)
  (cd "$work/data/redial" && "${py[@]}" extract_subkg.py)
  python3 - "$work/data/redial" data/redial <<'EOF'
import json, sys
def load(d):
    e = json.load(open(f"{d}/entity2id.json")); r = json.load(open(f"{d}/relation2id.json"))
    ie = {v: k for k, v in e.items()}; ir = {v: k for k, v in r.items()}
    kg = json.load(open(f"{d}/dbpedia_subkg.json"))
    edges = {(ie[int(h)], ir[rel], ie[t]) for h, rts in kg.items() for rel, t in rts}
    return set(e), set(r), edges
(e1, r1, x1), (e2, r2, x2) = load(sys.argv[1]), load(sys.argv[2])
print(f"entities rebuilt {len(e1)} committed {len(e2)}: only rebuilt {len(e1 - e2)}, only committed {len(e2 - e1)}")
print(f"relations equal: {r1 == r2}")
print(f"edges rebuilt {len(x1)} committed {len(x2)}: only rebuilt {len(x1 - x2)}, only committed {len(x2 - x1)}")
ok = e1 == e2 and r1 == r2 and x1 == x2
print("REDIAL CHECK: " + ("MATCH" if ok else "DIFFERENT"))
EOF
  exit 0
fi

out=data/inspired
pre=data/inspired_pre
[[ ! -e $out/MANIFEST.sha256 && ! -e $out/entity2id.json && ! -e $pre ]] || { echo "ABORT: $out is already built or $pre exists" >&2; exit 1; }
mkdir -p "$work/data/inspired"
cp data/inspired/{train,dev,test}.jsonl data/inspired/{extract_subkg.py,remove_entity.py,relation_set.json} "$work/data/inspired/"
"${py[@]}" data/dbpedia/prefilter_kg.py --dataset inspired --data-dir data/inspired --dump "$dump" \
  --out "$work/data/dbpedia/mappingbased-objects_lang=en_202112.ttl"
(cd "$work/data/dbpedia" && "${py[@]}" extract_kg.py)
(cd "$work/data/inspired" && "${py[@]}" extract_subkg.py && "${py[@]}" remove_entity.py)
for variant in pre mask; do
  mkdir "$work/$variant"
  cp "$work/data/inspired/entity2id.json" "$work"/data/inspired/*_data_dbpedia.jsonl "$work/$variant/"
done
cp src/data/inspired/process.py "$work/pre/"
cp src/data/inspired/process_mask.py "$work/mask/"
(cd "$work/pre" && "${py[@]}" process.py)
(cd "$work/mask" && "${py[@]}" process_mask.py)
mkdir -p "$pre"
cp "$work"/data/inspired/{dbpedia_subkg.json,entity2id.json,relation2id.json} "$work"/data/inspired/*_data_dbpedia.jsonl "$out/"
cp "$work"/mask/*_data_processed.jsonl "$work/mask/item_ids.json" "$out/"
cp "$work"/pre/*_data_processed.jsonl "$work/pre/item_ids.json" "$pre/"
for dir in "$out" "$pre"; do
  (cd "$dir" && find . -type f ! -name MANIFEST.sha256 -printf '%P\n' | LC_ALL=C sort | xargs sha256sum > MANIFEST.sha256)
done
wc -l "$out"/*_data_processed.jsonl "$pre"/*_data_processed.jsonl
echo "built $out and $pre"
