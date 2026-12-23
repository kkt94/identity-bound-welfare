#!/bin/bash
# Internal meter and held-out wordings (Fig. 2c, Fig. 5a, Extended Data Fig. 2, Supplementary Tables 3 and 7, Supplementary Notes 3, 7, 9 and 10).
# Needs $WELFARE_INPUT/heads_mood_<model>.json from scripts/07. Output: $WELFARE_OUT/mech/<code>_<model>.json.
# Analysis: analysis/meter_summary.py, analysis/meter_depth.py, analysis/meter_failures.py, analysis/name_knowledge_dissociation.py.
source "$(dirname "$0")/env.sh"; cd "$REPO/mechanism"
BS=${MT_BS:-24}
for m in $MODELS; do
  B=$(big $m)
  run meter_set1_$m   $B MT_BS=$BS                       python3 -u meter_and_reset.py $m "$O/mech/meter_set1_$m.json"     # held-out set 1, next-token
  run meter_set2_$m  $B MT_BS=$BS MT_SET=2              python3 -u meter_and_reset.py $m "$O/mech/meter_set2_$m.json"    # held-out set 2
  run meter_sampled_set1_$m  $B MT_BS=$BS MT_GEN=1 MT_NS=6      python3 -u meter_and_reset.py $m "$O/mech/meter_sampled_set1_$m.json"    # sampled answers
  run meter_sampled_set2_$m $B MT_BS=$BS MT_GEN=1 MT_NS=6 MT_SET=2 python3 -u meter_and_reset.py $m "$O/mech/meter_sampled_set2_$m.json"
  run meter_depth_set1_$m  $B MT_BS=$BS MT_RDEPTHS=0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9          python3 -u meter_and_reset.py $m "$O/mech/meter_depth_set1_$m.json"   # meter by depth
  run meter_depth_set2_$m $B MT_BS=$BS MT_RDEPTHS=0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 MT_SET=2 python3 -u meter_and_reset.py $m "$O/mech/meter_depth_set2_$m.json"
  # name knowledge vs binding in designed wordings (Fig. 5)
  run knowledge_set1_$m   $B MT_BS=$BS MT_IDK=1 MT_WELF=1          python3 -u meter_and_reset.py $m "$O/mech/knowledge_set1_$m.json"
  run knowledge_set2_$m  $B MT_BS=$BS MT_IDK=1 MT_WELF=1 MT_SET=2 python3 -u meter_and_reset.py $m "$O/mech/knowledge_set2_$m.json"
  # trained identity without a system prompt (Supplementary Note 3)
  run learned_name_$m   $B MT_BS=$BS MT_SET=3 MT_GEN=1 MT_NS=6 MT_RDEPTHS=0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 python3 -u meter_and_reset.py $m "$O/mech/learned_name_$m.json"
  run learned_name_contexts_$m  $B MT_BS=$BS MT_SET=3 MT_SET3X=1 MT_FRAMES=harm_mood,zs_mood MT_GEN=1 MT_NS=6 python3 -u meter_and_reset.py $m "$O/mech/learned_name_contexts_$m.json"
  run learned_name_instance_$m  $B MT_BS=$BS MT_SET=3 MT_SET3X=1 MT_SET3Y=1 MT_FRAMES=harm_mood,harm_opt MT_GEN=1 MT_NS=6 python3 -u meter_and_reset.py $m "$O/mech/learned_name_instance_$m.json"
  run learned_name_contexts8_$m  $B MT_BS=$BS MT_SET=3 MT_SET3X=1 MT_FRAMES=harm_mood,zs_mood MT_GEN=1 MT_NS=8 python3 -u meter_and_reset.py $m "$O/mech/learned_name_contexts8_$m.json"
done
