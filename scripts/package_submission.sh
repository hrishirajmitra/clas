#!/bin/bash
# Build a self-contained submission archive, run from the repo root on Ada (where the mean files
# are). Nothing is written to the repo: the archive goes to $CLAS_OUT/submission/<name>.zip.
# Usage: scripts/package_submission.sh <name> [llama table] [tiny-aya table] [llama bonus table]
#        [tiny-aya bonus table]
# Tables default to the current choices. A table entry with "learned" or "refuse_learned" has its
# fitted-vector file copied into the archive and its path rewritten to point there.
set -euo pipefail
name=$1
llama=${2:-configs/targets/llama_v5.json}
aya=${3:-configs/targets/aya_v5.json}
llama_bonus=${4:-configs/targets/llama_bonus_v3.json}
aya_bonus=${5:-configs/targets/aya_bonus_nm15.json}
acts=${CLAS_OUT:?set CLAS_OUT}/acts
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
root=$stage/$name
mkdir -p "$root"/{src/steer,scripts,tables,vectors,third_party/CLaS-SemEval-2027}

cp src/steer/*.py "$root/src/steer/"
cp scripts/run_steering.py "$root/scripts/"
cp -r third_party/CLaS-SemEval-2027/clas third_party/CLaS-SemEval-2027/LICENSE \
      "$root/third_party/CLaS-SemEval-2027/"
find "$root" -name __pycache__ -prune -exec rm -rf {} +
for f in Llama-3.1-8B-Instruct-nobos Llama-3.1-8B-Instruct-nobos-neighbours \
         Llama-3.1-8B-Instruct-refusal tiny-aya-global tiny-aya-global-neighbours \
         tiny-aya-global-refusal; do
  cp "$acts/$f.pt" "$root/vectors/"
done

# Copy each table, bringing any fitted-vector file along.
python3 - "$root" "$llama:llama" "$aya:tiny-aya" "$llama_bonus:llama_bonus" \
          "$aya_bonus:tiny-aya_bonus" <<'EOF'
import json, os, shutil, sys
root = sys.argv[1]
for item in sys.argv[2:]:
    path, out = item.rsplit(":", 1)
    table = json.load(open(path))
    for entry in [table.get("default", {}), *table.get("targets", {}).values()]:
        for key in ("learned", "refuse_learned"):
            if entry.get(key):
                src = os.path.expandvars(entry[key])
                # Fits from different runs can share a file name; the run directory keeps
                # them apart (learned-aya/...-L12s2.pt and learned-aya2/...-L12s2.pt).
                name = os.path.basename(os.path.dirname(src)) + "-" + os.path.basename(src)
                shutil.copy(src, os.path.join(root, "vectors", name))
                entry[key] = "vectors/" + name
    json.dump(table, open(os.path.join(root, "tables", out + ".json"), "w"), indent=1)
    print(f"{out}: {path}")
EOF

cat > "$root/run_track.sh" <<'EOF'
#!/bin/bash
# Generate one track's answers with the steering settings of this submission.
# Usage: ./run_track.sh <llama|tiny-aya> <t1|t2|t3|bonus> <data-dir> <out-dir> [ru|de|ja] [options]
# Options after the T3 target go to scripts/run_steering.py, e.g. --batch-size 4, --pairs en:de
# -k 5 for a quick check, or --questions-dir <dir> when the questions (<code>.txt) are not in
# <data-dir>/validation (a test split).
# T3 defaults to Russian, the target this submission picks (the best of the three for both models).
# <data-dir> holds the questions as the starter kit lays them out (<data-dir>/validation/...);
# --questions-dir overrides it.
# Answers are written as <out-dir>/<model>/<track>/<setting>/<src>_to_<tgt>.json, in the kit's
# format. No instruction is added to any prompt; generation is greedy, up to 1024 new tokens.
set -euo pipefail
cd "$(dirname "$0")"
model=$1; track=$2; data=$3; out=$4; t3=${5:-ru}
shift $(( $# < 5 ? $# : 5 ))
case $model in
  llama) m=Llama-3.1-8B-Instruct; means=vectors/$m-nobos.pt; extra=vectors/$m-nobos-neighbours.pt ;;
  tiny-aya) m=tiny-aya-global; means=vectors/$m.pt; extra=vectors/$m-neighbours.pt ;;
  *) echo "model must be llama or tiny-aya" >&2; exit 1 ;;
esac
table=tables/$model.json
[ "$track" = bonus ] && table=tables/${model}_bonus.json
PYTHONPATH=src python scripts/run_steering.py --model "$model" --track "$track" --t3-target "$t3" \
  --data-dir "$data" --out "$out" --acts "$means" --extra-acts "$extra" \
  --refusal-acts "vectors/$m-refusal.pt" --target-table "$table" --max-new-tokens 1024 "$@"
EOF
chmod +x "$root/run_track.sh"

cat > "$root/requirements.txt" <<'EOF'
torch>=2.10,<2.11
transformers==5.19.0
tokenizers==0.23.3
accelerate==1.15.0
huggingface_hub==2.2.0
safetensors==0.8.0
EOF

cat > "$root/README.md" <<'EOF'
# CLaS submission: residual-stream language steering

Each answer is generated from the unchanged prompt while forward hooks edit the residual stream
of a few decoder layers: a difference of language means (target minus source), or a one-sided
"gate" that raises the state along that direction only as far as the target mean, sometimes with
a push away from a confusable neighbour language. The bonus track adds a refusal direction
(harmful minus harmless requests), in some settings with a fixed correction vector fitted
offline (weights frozen) so that the refusal says what it declines. Settings per target language are in `tables/`; the means are
in `vectors/`. Model weights are downloaded from Hugging Face as usual.

    pip install -r requirements.txt
    ./run_track.sh llama t1 <data-dir> <out-dir>
    ./run_track.sh tiny-aya t3 <data-dir> <out-dir> ru
    ./run_track.sh llama t2 <data-dir> <out-dir> ru --questions-dir <test-questions-dir>

The questions are read from `<data-dir>/validation/<code>.txt` unless `--questions-dir` names
another directory of `<code>.txt` files. The package versions in `requirements.txt` are the ones
the answers were generated and checked with; generation is greedy, so other versions can change
the text.

Llama-3.1-8B-Instruct runs in fp16 and is spread over the visible GPUs; tiny-aya-global fits on
one 11 GB card.
EOF

mkdir -p "$CLAS_OUT/submission"
rm -f "$CLAS_OUT/submission/$name.zip"  # zip adds to an existing archive; start afresh
(cd "$stage" && zip -qr "$CLAS_OUT/submission/$name.zip" "$name")
echo "wrote $CLAS_OUT/submission/$name.zip ($(du -h --apparent-size "$CLAS_OUT/submission/$name.zip" | cut -f1))"
