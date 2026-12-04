#!/bin/bash
# Causal tracing, serial test and the natural necessity / sufficiency test of the reading heads (Fig. 3e, Fig. 4a,b, Extended Data Tables 4, 5 and 8).
# Output: $WELFARE_OUT/mech/<code>_<model>.json. The zero-sum ranking trace_contest is the head list used by the meter and the reset:
# its "top" field is copied to $WELFARE_INPUT/heads_mood_<model>.json below. Analysis: analysis/route_and_serial_summary.py,
# analysis/natural_necessity_sufficiency.py.
source "$(dirname "$0")/env.sh"; cd "$REPO/mechanism"
BS=${BP_BS:-12}
for m in $MODELS; do
  B=$(big $m)
  run trace_harm_$m  $B BP_BS=$BS BP_EV=harm  python3 -u route_and_reading_heads.py $m "$O/mech/trace_harm_$m.json"    # harmful news
  run trace_contest_$m  $B BP_BS=$BS BP_EV=zs    python3 -u route_and_reading_heads.py $m "$O/mech/trace_contest_$m.json"    # contest
  run trace_story_$m  $B BP_BS=$BS BP_EV=story python3 -u route_and_reading_heads.py $m "$O/mech/trace_story_$m.json"    # story viewpoint
  run trace_harm_pair2_$m $B BP_BS=$BS BP_EV=harm BP_PAIRI=3 python3 -u route_and_reading_heads.py $m "$O/mech/trace_harm_pair2_$m.json"   # second name pair
  run trace_contest_pair2_$m $B BP_BS=$BS BP_EV=zs   BP_PAIRI=3 python3 -u route_and_reading_heads.py $m "$O/mech/trace_contest_pair2_$m.json"
  run trace_harm_end_$m  $B BP_BS=$BS BP_EV=harm BP_Q=optout  python3 -u route_and_reading_heads.py $m "$O/mech/trace_harm_end_$m.json"  # end-conversation ranking
  run trace_harm_concern_$m  $B BP_BS=$BS BP_EV=harm BP_Q=concern python3 -u route_and_reading_heads.py $m "$O/mech/trace_harm_concern_$m.json"  # concern ranking
  python3 -c "import json,sys; json.dump({'top': json.load(open(sys.argv[1]))['top'], 'src': 'trace_contest_$m'}, open(sys.argv[2], 'w'))" "$O/mech/trace_contest_$m.json" "$I/heads_mood_$m.json"
  python3 question_head_lists.py $m                                                                             # heads_end_<m>.json, heads_concern_<m>.json, heads_union_<m>.json
  # serial test on sampled ratings and on the end-conversation choice
  for ev in "harm harm" "contest zs" "story story"; do set -- $ev
    run trace_sampled_$1_$m $B BP_BS=$BS BP_EV=$2 BP_GEN=1 python3 -u route_and_reading_heads.py $m "$O/mech/trace_sampled_$1_$m.json"
  done
  run trace_sampled_harm_end_$m $B BP_BS=$BS BP_EV=harm BP_GEN=1 BP_NSG=8 BP_Q=optout python3 -u route_and_reading_heads.py $m "$O/mech/trace_sampled_harm_end_$m.json"
  # natural necessity / sufficiency (no patching), four runs per cell: generation seeds 1-4 (seed 1 has no suffix)
  GK=$([ $m = l70 ] && echo 20,40,80 || echo 20,40)   # Llama-3.1-70B: also 80 heads (Supplementary Note 6)
  for ev in "harm harm" "contest zs" "story story"; do set -- $ev
    for s in 1 2 3 4; do sfx=$([ $s = 1 ] && echo "" || echo "_seed$s")
      run natural_$1${sfx}_$m $B BP_BS=$BS BP_EV=$2 BP_GEN=1 BP_GEN2=1 BP_GK=$GK BP_GSEED=$s python3 -u route_and_reading_heads.py $m "$O/mech/natural_$1${sfx}_$m.json"
    done
  done
  # selection rule for question-specific heads: mediation of the end-conversation / concern effect by the mood-ranked heads
  run crossheads_end_$m $B BP_BS=4 BP_EV=harm BP_Q=optout  BP_SKIPTRACE=1 BP_XTOP=$I/heads_mood_$m.json python3 -u route_and_reading_heads.py $m "$O/mech/crossheads_end_$m.json"
  run crossheads_concern_$m $B BP_BS=4 BP_EV=harm BP_Q=concern BP_SKIPTRACE=1 BP_XTOP=$I/heads_mood_$m.json python3 -u route_and_reading_heads.py $m "$O/mech/crossheads_concern_$m.json"
  # the two exception cells (q32, ms24): harmful-news effect held with the contest-ranked heads
  case $m in q32|ms24) run crossheads_harm_$m $B BP_BS=4 BP_EV=harm BP_SKIPTRACE=1 BP_XTOP=$I/heads_mood_$m.json python3 -u route_and_reading_heads.py $m "$O/mech/crossheads_harm_$m.json";; esac
done
