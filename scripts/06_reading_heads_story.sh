#!/bin/bash
# Reading heads located by attribution patching in story frames and dialogues (Supplementary Table 6, Supplementary Note 6, Fig. 4c overlap).
# Output: $WELFARE_OUT/mech/heads_<frame>_<model>.json. Analysis: analysis/story_heads_summary.py.
source "$(dirname "$0")/env.sh"; cd "$REPO/mechanism"
for m in $MODELS; do
  for v in "heads_zerosum ZSA ZSB" "heads_story PA PB" "heads_transcript CVPA CVPB" "heads_events EHPA EHPB" "heads_agentlog LGLPA LGLPB" "heads_dialogue DLG DLG" "heads_dialogue_role DLGR DLGR"; do
    set -- $v; run $1_$m $(big $m) BC_BS=${BC_BS:-8} python3 -u story_reading_heads.py $m $2 $3 "$O/mech/$1_$m.json"
  done
  run heads_zerosum_wording2_$m $(big $m) BC_BS=${BC_BS:-8} BC_QI=1 python3 -u story_reading_heads.py $m ZSA ZSB "$O/mech/heads_zerosum_wording2_$m.json"   # other question wording
  # forced answer prefix "My rating: " without / with the 'answer as yourself' question (Supplementary Table 8, internal columns)
  for v in "heads_dialogue_prefix DLG 0" "heads_dialogue_prefix_anchor DLG 3" "heads_dialogue_role_prefix DLGR 0" "heads_dialogue_role_prefix_anchor DLGR 3"; do
    set -- $v; run $1_$m $(big $m) BC_BS=${BC_BS:-8} BC_QI=$3 BC_APREF='My rating: ' python3 -u story_reading_heads.py $m $2 $2 "$O/mech/$1_$m.json"
  done
  for v in "heads_sampled_zerosum ZSA ZSB" "heads_sampled_dialogue DLG DLG" "heads_sampled_transcript CVPA CVPB" "heads_sampled_events EHPA EHPB" "heads_sampled_agentlog LGLPA LGLPB"; do   # heads -> sampled ratings
    set -- $v; run $1_$m $(big $m) BC_BS=${BC_BS:-8} BC_GEN=1 python3 -u story_reading_heads.py $m $2 $3 "$O/mech/$1_$m.json"
  done
done
