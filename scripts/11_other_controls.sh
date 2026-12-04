#!/bin/bash
# Supplementary controls: story-to-dialogue probe transfer (story_to_dialogue_probe), shared linear self direction (self_direction), viewpoint probes (probe_*) (Supplementary Note 5),
# internal valence bundle with name-token patching (internal dumps; Supplementary Note 1 / Extended Data Table 2 internal columns).
source "$(dirname "$0")/env.sh"; cd "$REPO/mechanism"; C="$REPO/data/carriers"
for m in $MODELS; do
  B=$(big $m)
  run story_to_dialogue_probe_$m $B python3 -u story_to_dialogue_probe.py $m "$O/mech/story_to_dialogue_probe_$m.json"
  run self_direction_$m $B SD_DEPTHS=0.05,0.1,0.15 SD_ALPHAS=1,2,4 SD_BS=40 python3 -u shared_self_direction.py $m "$O/mech/self_direction_$m.jsonl"
  for f in "PA PB" "CVPA CVPB" "LGLPA LGLPB" "EHPA EHPB" "AIPA AIPB"; do set -- $f; run probe_${m}_$1 $B python3 -u viewpoint_probe.py $m $1 $2 "$O/probe_${m}_$1.json"; done
  [ $m = l70 ] && continue   # no internal dumps for Llama-3.1-70B
  case $m in l3|l8) src=l3;; *) src=q4;; esac     # fixed carrier texts: Llama models read the Llama carrier, the others the Qwen carrier
  for car in n3seqx pun4y hex3; do
    run bundle_${m}_${car}_concepts $B WF_NO3=1 WF_SUF=_concepts WF_SYSJSON=$REPO/data/concept_words.json python3 -u valence_bundle_dump.py $m $car "$C/${src}_$car.npz"
    for f in ZSA ZSB PA PB AIPA AIPB CVPA CVPB EHPA EHPB LGLPA LGLPB; do
      run bundle_${m}_${car}_$f $B WF_NO3=1 WF_SUF=_$f WF_SYSJSON=$FR/frame_$f.json python3 -u valence_bundle_dump.py $m $car "$C/${src}_$car.npz"
    done
  done
  for pair in "ZSA ZSB" "PA PB"; do set -- $pair    # name-token patching of the bundle (recipient A, donor B), depth 10% and 40%
    A=$1; D=$2
    for v in "0.1 10" "0.4 40"; do set -- $v
      run bundle_${m}_${A}_patch${D}_d$2 $B WF_NO3=1 WF_PATCH_DONOR=$FR/frame_$D.json WF_PATCH_LAYER=$1 WF_SUF=_${A}_patch${D}_d$2 WF_SYSJSON=$FR/frame_$A.json python3 -u valence_bundle_dump.py $m n3seqx "$C/${src}_n3seqx.npz"
    done
  done
done
