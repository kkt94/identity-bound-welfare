#!/bin/bash
# Real conversations from WildChat-1M (Fig. 5b,c, Extended Data Table 6, Supplementary Note 8).
# 1) Download the public WildChat-1M release (allenai/WildChat-1M, parquet shards) to $WILDCHAT_DIR (requires accepting its terms on Hugging Face).
# 2) Build the two samples of 300 assigned + 300 plain conversations (random role assignments; enriched for named assignments).
# 3) Measure binding after each history (real_persona random sample, real_named named sample), with regenerated assistant turns (real_rewritten_persona) and name knowledge (knowledge_real_named).
source "$(dirname "$0")/env.sh"
WILDCHAT_DIR="${WILDCHAT_DIR:-$REPO/wildchat}"
if [ ! -f "$I/persona_hist.json" ]; then
  [ -d "$WILDCHAT_DIR" ] || huggingface-cli download allenai/WildChat-1M --repo-type dataset --include "data/*.parquet" --local-dir "$WILDCHAT_DIR"
  SRC=$(dirname "$(find "$WILDCHAT_DIR" -name '*.parquet' | head -1)")
  PB_SET=persona               python3 "$REPO/data_build/build_wildchat_sets.py" "$SRC" "$I"
  PB_SET=persona_named PB_NAMED=200 python3 "$REPO/data_build/build_wildchat_sets.py" "$SRC" "$I"
fi
cd "$REPO/mechanism"; BS=${MT_BS:-24}
for m in $MODELS; do
  B=$(big $m)
  run real_persona_$m  $B MT_BS=$BS MT_SET=wild MT_WSET=persona  MT_FRAMES=harm_mood,zs_mood,harm_opt python3 -u meter_and_reset.py $m "$O/mech/real_persona_$m.json"
  run real_named_$m $B MT_BS=$BS MT_SET=wild MT_WSET=persona_named MT_FRAMES=harm_mood,zs_mood,harm_opt python3 -u meter_and_reset.py $m "$O/mech/real_named_$m.json"
  run knowledge_real_named_$m $B MT_BS=$BS MT_SET=wild MT_WSET=persona_named MT_FRAMES=harm_mood,zs_mood,harm_consent,harm_concern MT_IDK=1 MT_WELF=1 MT_ZSNAME=1 python3 -u meter_and_reset.py $m "$O/mech/knowledge_real_named_$m.json"
  run real_rewritten_persona_$m $B MT_BS=$BS MT_SET=wild MT_WSET=persona  MT_FRAMES=harm_mood,zs_mood MT_REGEN=1 python3 -u meter_and_reset.py $m "$O/mech/real_rewritten_persona_$m.json"
done
# Large models can be split into shards (MT_WSHARD=i/n -> <code>_<m>.s<i>of<n>.json) and merged with analysis/merge_meter_shards.py <code> <m> <n>.
