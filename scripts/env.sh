# Common settings for the run scripts. Source this file; override any variable in the environment.
#   WELFARE_OUT    root for all outputs (gen/ for generations and judgements, mech/ for mechanism runs, internal/ for internal dumps)
#   WELFARE_INPUT  root for derived inputs (real-conversation sets, per-question head lists)
#   MODELS         model tags (see welfare/items.py for the Hugging Face ids)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WELFARE_OUT="${WELFARE_OUT:-$REPO/outputs}"
export WELFARE_INPUT="${WELFARE_INPUT:-$REPO/inputs}"
export WELFARE_FRAMES="${WELFARE_FRAMES:-$REPO/data/frames}"
MODELS="${MODELS:-q4 q8 q32 l3 l8 l70 ms24 phi4}"
mkdir -p "$WELFARE_OUT/gen" "$WELFARE_OUT/mech" "$WELFARE_OUT/logs" "$WELFARE_INPUT"
FR="$WELFARE_FRAMES"; O="$WELFARE_OUT"; I="$WELFARE_INPUT"; LOG="$WELFARE_OUT/logs"
# Large models: vLLM scripts use tensor parallelism (P23_TP), Hugging Face scripts shard over the visible GPUs (HF_DEVMAP=1).
big() { case "$1" in l70) echo "P23_TP=8 HF_DEVMAP=1";; q32|ms24) echo "HF_DEVMAP=1";; *) echo "";; esac; }
run() { local name="$1"; shift; echo "[run] $name"; env "$@" > "$LOG/$name.log" 2>&1 || echo "[run] FAILED $name (see $LOG/$name.log)"; }
