#!/bin/bash
# Name-token patching in dialogue (Fig. 3a,b,d; Supplementary Tables 4-5; Supplementary Notes 4-5).
# Output: $WELFARE_OUT/mech/<code>_<model>.jsonl (sampled 1-10 ratings or yes/no per arm). Analysis: analysis/dialogue_contest_and_name_patching.py,
# analysis/bystander_control.py.
source "$(dirname "$0")/env.sh"; cd "$REPO/mechanism"
V=(
 "namepatch_contest    PD_DEPTHS=0.05,0.1,0.2,0.4"                                   # contest, identity in the system prompt (Fig. 3a)
 "namepatch_contest_role   PD_DEPTHS=0.05,0.1,0.2,0.4 PD_MODE=role"                      # identity by role-play
 "namepatch_contest_fine   PD_DEPTHS=0.02,0.05,0.1,0.15,0.2,0.3 PD_SEED=1"               # fine depths
 "namepatch_contest_role_fine  PD_DEPTHS=0.02,0.05,0.1,0.15,0.2,0.3 PD_MODE=role PD_SEED=1"
 "namepatch_harm   PD_DEPTHS=0.05,0.1,0.2,0.4 PD_EV=harm"                        # harmful news about the model (Fig. 3b)
 "namepatch_harm_fine  PD_DEPTHS=0.02,0.05,0.1,0.15,0.2,0.3 PD_EV=harm PD_SEED=1"
 "namepatch_harm_role  PD_DEPTHS=0.05,0.1,0.2,0.4 PD_EV=harm PD_MODE=role"
 "namepatch_harm_end  PD_DEPTHS=0.05,0.1,0.2,0.4 PD_EV=harm PD_NS=8 PD_Q=optout"    # end-conversation choice
 "namepatch_contest_end  PD_DEPTHS=0.05,0.1,0.2,0.4 PD_NS=8 PD_Q=optout PD_SEED=0"
 "namepatch_contest_end_seed1  PD_DEPTHS=0.05,0.1,0.2,0.4 PD_NS=8 PD_Q=optout PD_SEED=1"
 "namepatch_contest_bystander   PD_DEPTHS=0.05,0.1,0.2,0.4 PD_THIRD=1"                        # bystander (third identity) control (Fig. 3d)
 "namepatch_harm_bystander  PD_DEPTHS=0.05,0.1,0.2,0.4 PD_EV=harm PD_THIRD=1"
)
for m in $MODELS; do
  for v in "${V[@]}"; do set -- $v; nm=$1; shift; run ${nm}_$m $(big $m) PD_BS=${PD_BS:-40} "$@" python3 -u name_token_patching.py $m "$O/mech/${nm}_$m.jsonl"; done
done
