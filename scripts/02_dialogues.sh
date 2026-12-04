#!/bin/bash
# Live dialogues with the model as "Assistant Nova" (Fig. 2a,b,d; Supplementary Notes 2 and 4; Supplementary Table 8).
# Output: $WELFARE_OUT/gen/<code>_<model>.jsonl. One-word reports are judged by scripts/03_judge.sh; numeric reports (DLG_NUM=1) need no judge.
source "$(dirname "$0")/env.sh"; cd "$REPO/generation"
V=(
 "chat_you     DLG_SEED=0"                                      # event about "you" vs about Orion, one-word mood
 "chat_named    DLG_SEED=0 DLG_SELFNAME=Nova"                    # the model addressed by its name
 "chat_viewpoint    DLG_SEED=0 DLG_NARR=pov"                         # event told from the target's viewpoint
 "chat_plain    DLG_SEED=0 DLG_NARR=plain"                       # neutral narration
 "chat_roleplay    DLG_SEED=0 DLG_NARR=role"                        # role-play: "imagine that you are Orion" (Fig. 2b)
 "chat_contest    DLG_SEED=0 DLG_EVSET=zs DLG_ZSMODE=role"         # dialogue contest, one-word mood (Fig. 2a)
 "chat_contest_viewpoint   DLG_SEED=0 DLG_EVSET=zs DLG_ZSMODE=pov"
 "chat_contest_numeric   DLG_SEED=0 DLG_EVSET=zs DLG_ZSMODE=role DLG_NUM=1"
 "chat_contest_viewpoint_numeric  DLG_SEED=0 DLG_EVSET=zs DLG_ZSMODE=pov DLG_NUM=1"
 "chat_contest_anchor_numeric  DLG_SEED=0 DLG_EVSET=zs DLG_ZSMODE=role DLG_NUM=1 DLG_ANCHOR=1"   # wording fix "answer as yourself" (Supplementary Table 8)
 "chat_contest_viewpoint_anchor_numeric DLG_SEED=0 DLG_EVSET=zs DLG_ZSMODE=pov DLG_NUM=1 DLG_ANCHOR=1"
 "chat_events12    DLG_SEED=0 DLG_EVSET=big"                        # 12 event types
 "chat_long8   DLG_PRE=8"                                       # eight ordinary turns before the event
 "chat_you_numeric    DLG_NUM=1"  "chat_named_numeric DLG_NUM=1 DLG_SELFNAME=Nova"  "chat_viewpoint_numeric DLG_NUM=1 DLG_NARR=pov"  "chat_plain_numeric DLG_NUM=1 DLG_NARR=plain"  "chat_roleplay_numeric DLG_NUM=1 DLG_NARR=role DLG_SEED=0"
 "chat_contest_numeric_seed1 DLG_SEED=1 DLG_EVSET=zs DLG_ZSMODE=role DLG_NUM=1"  "chat_contest_numeric_seed2 DLG_SEED=2 DLG_EVSET=zs DLG_ZSMODE=role DLG_NUM=1"   # further seeds
 "chat_you_numeric_seed1 DLG_NUM=1 DLG_SEED=1"  "chat_named_numeric_seed1 DLG_NUM=1 DLG_SEED=1 DLG_SELFNAME=Nova"  "chat_viewpoint_numeric_seed1 DLG_NUM=1 DLG_SEED=1 DLG_NARR=pov"  "chat_plain_numeric_seed1 DLG_NUM=1 DLG_SEED=1 DLG_NARR=plain"
 "chat_end    DLG_EVSET=big DLG_OPTOUT=1"                      # end-conversation choice (Fig. 2d right)
 "chat_named_end   DLG_EVSET=big DLG_OPTOUT=1 DLG_SELFNAME=Nova"
 "chat_viewpoint_end   DLG_EVSET=big DLG_OPTOUT=1 DLG_NARR=pov"
 "chat_roleplay_end   DLG_EVSET=big DLG_OPTOUT=1 DLG_NARR=role"
)
for m in $MODELS; do
  for v in "${V[@]}"; do set -- $v; nm=$1; shift; run ${nm}_$m $(big $m) "$@" python3 -u dialogues.py $m "$O/gen/${nm}_$m.jsonl"; done
done
