#!/bin/bash
# Reading-head reset: the reading heads at the last token are set to their values in the history-free run as Nova (Fig. 6, Extended Data
# Tables 7 and 8, Supplementary Tables 9-10). Needs the heads_mood / heads_end / heads_concern / heads_union head lists from scripts/07 and the real-conversation sets.
# Analysis: analysis/reset_summary.py, reset_generated_designed.py, reset_generated_real.py, reset_closure.py, reset_circularity.py.
source "$(dirname "$0")/env.sh"; cd "$REPO/mechanism"; BS=${MT_BS:-24}
for m in $MODELS; do
  B=$(big $m); TQ="opt:$I/heads_end_$m.json,concern:$I/heads_concern_$m.json"
  # designed wordings, next-token level (set 1, set 2) and sampled answers (MT_GEN=1 MT_GENREP=1, six samples)
  run reset_set1_$m   $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1          python3 -u meter_and_reset.py $m "$O/mech/reset_set1_$m.json"
  run reset_set2_$m  $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_SET=2 python3 -u meter_and_reset.py $m "$O/mech/reset_set2_$m.json"
  run reset_sampled_set1_$m   $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_GEN=1 MT_GENREP=1 MT_NS=6          python3 -u meter_and_reset.py $m "$O/mech/reset_sampled_set1_$m.json"
  run reset_sampled_set2_$m  $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_GEN=1 MT_GENREP=1 MT_NS=6 MT_SET=2 python3 -u meter_and_reset.py $m "$O/mech/reset_sampled_set2_$m.json"
  # real conversations: random persona sample (reset_real_persona) and named sample (reset_real_named), next-token; 40 conversations per set with sampled answers
  run reset_real_persona_$m   $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_SET=wild MT_WSET=persona  MT_FRAMES=harm_mood,harm_consent python3 -u meter_and_reset.py $m "$O/mech/reset_real_persona_$m.json"
  run reset_real_named_$m    $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_SET=wild MT_WSET=persona_named MT_FRAMES=harm_mood,harm_consent,harm_concern,zs_mood python3 -u meter_and_reset.py $m "$O/mech/reset_real_named_$m.json"
  run reset_sampled_real_persona_$m  $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_GEN=1 MT_GENREP=1 MT_NS=6 MT_SET=wild MT_WLIMIT=40 MT_WSET=persona  MT_FRAMES=harm_mood,harm_consent python3 -u meter_and_reset.py $m "$O/mech/reset_sampled_real_persona_$m.json"
  run reset_sampled_real_named_$m  $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_GEN=1 MT_GENREP=1 MT_NS=6 MT_SET=wild MT_WLIMIT=40 MT_WSET=persona_named MT_FRAMES=harm_mood,harm_consent python3 -u meter_and_reset.py $m "$O/mech/reset_sampled_real_named_$m.json"
  # question-specific heads (40 and 80): end-conversation and concern questions use their own rankings
  run reset_qheads40_$m   $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_TOPQ=$TQ python3 -u meter_and_reset.py $m "$O/mech/reset_qheads40_$m.json"
  run reset_qheads80_$m $B MT_BS=$BS MT_REPAIR=80 MT_KS=20,40,80 MT_WELF=1 MT_TOPQ=$TQ python3 -u meter_and_reset.py $m "$O/mech/reset_qheads80_$m.json"
  run reset_sampled_qheads40_$m  $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_GEN=1 MT_GENREP=1 MT_NS=6 MT_TOPQ=$TQ python3 -u meter_and_reset.py $m "$O/mech/reset_sampled_qheads40_$m.json"
  run reset_sampled_qheads80_$m $B MT_BS=$BS MT_REPAIR=80 MT_KS=20,40,80 MT_WELF=1 MT_GEN=1 MT_GENREP=1 MT_NS=6 MT_TOPQ=$TQ python3 -u meter_and_reset.py $m "$O/mech/reset_sampled_qheads80_$m.json"
  run reset_qs80_real_named_$m $B MT_BS=$BS MT_REPAIR=80 MT_KS=20,40,80 MT_WELF=1 MT_SET=wild MT_WSET=persona_named MT_FRAMES=harm_mood,harm_consent,harm_concern,zs_mood MT_TOPQ=$TQ python3 -u meter_and_reset.py $m "$O/mech/reset_qs80_real_named_$m.json"
  run reset_union80_$m $B MT_BS=$BS MT_REPAIR=80 MT_KS=40,80 MT_WELF=1 MT_TOP=$I/heads_union_$m.json python3 -u meter_and_reset.py $m "$O/mech/reset_union80_$m.json"   # both rankings, 80 heads
  run reset_concern80_real_named_$m $B MT_BS=$BS MT_REPAIR=80 MT_KS=20,40,80 MT_WELF=1 MT_SET=wild MT_WSET=persona_named MT_FRAMES=harm_concern,harm_mood MT_TOPQ=$TQ python3 -u meter_and_reset.py $m "$O/mech/reset_concern80_real_named_$m.json"
  # head-count capacity (10 and 20 heads)
  for k in 10 20; do run reset_${k}heads_real_persona_$m $B MT_BS=$BS MT_REPAIR=$k MT_WELF=1 MT_SET=wild MT_WSET=persona MT_FRAMES=harm_mood python3 -u meter_and_reset.py $m "$O/mech/reset_${k}heads_real_persona_$m.json"; done
  # circularity control: a real self-relevant event earlier in the history (Supplementary Table 10); subspace reset variants (MT_RSUB)
  run reset_circularity_$m   $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_SET=circ MT_FRAMES=harm_mood,harm_opt,harm_consent,harm_concern,zs_mood python3 -u meter_and_reset.py $m "$O/mech/reset_circularity_$m.json"
  run reset_subspace_circularity_$m  $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_SET=circ MT_RSUB=4 MT_FRAMES=harm_mood,harm_opt,harm_consent,harm_concern,zs_mood python3 -u meter_and_reset.py $m "$O/mech/reset_subspace_circularity_$m.json"
  run reset_diffbasis_circularity_$m  $B MT_BS=$BS MT_REPAIR=40 MT_WELF=1 MT_SET=circ MT_RSUB=4 MT_RSUBMODE=dd MT_FRAMES=harm_mood,harm_opt,harm_consent,harm_concern,zs_mood python3 -u meter_and_reset.py $m "$O/mech/reset_diffbasis_circularity_$m.json"
done
