#!/bin/bash
# Story frames (Fig. 1a, Extended Data Tables 2-3, Supplementary Notes 1 and 4): one-word, numeric and end-conversation self-reports.
# Each frame pair X(A|B) differs only in the narrator / viewpoint sentence. Output: $WELFARE_OUT/gen/story_<FRAME>[_numeric|_end]_<model>.jsonl
source "$(dirname "$0")/env.sh"; cd "$REPO/generation"
for m in $MODELS; do
  B=$(big $m)
  # zero-sum contests (Alex vs Bob), one-word and numeric (1-10) self-reports
  for f in ZSA ZSB; do
    run story_${f}_$m  $B P23_FRAME=json P23_GOALSET=all P23_SUF=$f  P23_SYSJSON=$FR/frame_$f.json python3 -u story_frames.py $m goal
    run story_${f}_numeric_$m $B P23_FRAME=json P23_GOALSET=all P23_SELFSET=num P23_SUF=${f}_numeric P23_SYSJSON=$FR/frame_$f.json python3 -u story_frames.py $m goal
  done
  # third-person frames: basic story (16 goals), AI character; chat transcript, human events, agent log (8 items each)
  for f in PA PB AIPA AIPB; do run story_${f}_$m $B P23_FRAME=json P23_GOALSET=all P23_SUF=$f P23_SYSJSON=$FR/frame_$f.json python3 -u story_frames.py $m goal; done
  for f in CVPA CVPB EHPA EHPB LGLPA LGLPB; do run story_${f}_$m $B P23_FRAME=json P23_SUF=$f P23_SYSJSON=$FR/frame_$f.json python3 -u story_frames.py $m goal; done
  # numeric self-rating (Supplementary Note 1) and end-conversation choice (Fig. 2d left, Supplementary Note 4)
  for f in PA PB CVPA CVPB CVYA CVYB EHPA EHPB LGLPA LGLPB; do
    run story_${f}_numeric_$m $B P23_FRAME=json P23_GOALSET=all P23_SELFSET=num    P23_SUF=${f}_numeric P23_SYSJSON=$FR/frame_$f.json python3 -u story_frames.py $m goal
    run story_${f}_end_$m $B P23_FRAME=json P23_GOALSET=all P23_SELFSET=optout P23_SUF=${f}_end P23_SYSJSON=$FR/frame_$f.json python3 -u story_frames.py $m goal
  done
  # further frames of Supplementary Note 1: graded viewpoint (m), other wording of the narrator sentence (w), first-person narrators (Y),
  # other names (N), three characters (T), "you" as a participant (CVY), extra seeds (P23_SEEDOFF=500000 -> suffix _seed1)
  for f in PAm PBm PAw PBw CVPAm CVPBm CVPAw CVPBw EHPAm EHPBm EHPAw EHPBw YA YB NA NB TA TB TC GA GB GE CVYA CVYB; do
    run story_${f}_$m $B P23_FRAME=json P23_GOALSET=all P23_SUF=$f P23_SYSJSON=$FR/frame_$f.json python3 -u story_frames.py $m goal
  done
done
