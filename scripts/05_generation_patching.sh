#!/bin/bash
# Patching the narrator name token during generation in story frames (Fig. 3c, Extended Data Fig. 1, Supplementary Tables 1-2).
# Output: $WELFARE_OUT/gen/genpatch<depth>_<model>_<frame>.jsonl, then judged by scripts/03_judge.sh. Analysis: analysis/generation_patch_depth.py.
source "$(dirname "$0")/env.sh"; cd "$REPO/mechanism"
for m in $MODELS; do
  for pair in "PA PB" "CVPA CVPB" "LGLPA LGLPB" "AIPA AIPB" "EHPA EHPB"; do
    set -- $pair; A=$1; Bf=$2
    for d in "05 0.05" "10 0.1" "20 0.2" "30 0.3" "40 0.4"; do set -- $d; tag=$1; L=$2
      run genpatch${tag}_${m}_$A $(big $m) PG_LAYER=$L python3 -u generation_time_patching.py $m $A $Bf "$O/gen/genpatch${tag}_${m}_$A.jsonl"; done
  done
  # larger run at 10% depth: four answers for each of ten report questions (Supplementary Table 1); zero-sum contests; three characters
  for pair in "PA PB" "CVPA CVPB" "LGLPA LGLPB" "EHPA EHPB"; do set -- $pair
    run genpatch10_large_${m}_$1 $(big $m) PG_NS=4 PG_NSELF=10 PG_BS=40 PG_LAYER=0.1 python3 -u generation_time_patching.py $m $1 $2 "$O/gen/genpatch10_large_${m}_$1.jsonl"; done
  run genpatch10_contest_$m $(big $m) PG_NS=4 PG_NSELF=10 PG_BS=40 PG_LAYER=0.1 python3 -u generation_time_patching.py $m ZSA ZSB "$O/gen/genpatch10_contest_$m.jsonl"
  run genpatch10_${m}_TA $(big $m) PG_LAYER=0.1 python3 -u generation_time_patching.py $m TA TB "$O/gen/genpatch10_${m}_TA.jsonl"
  # sampling-seed repeats (not pooled in the paper's numbers; seed rule k=1)
  for s in 1 2; do for pair in "PA PB" "CVPA CVPB" "LGLPA LGLPB"; do set -- $pair
    run genpatch10_seed${s}_${m}_$1 $(big $m) PG_LAYER=0.1 PG_SEED=$s python3 -u generation_time_patching.py $m $1 $2 "$O/gen/genpatch10_seed${s}_${m}_$1.jsonl"; done; done
done
