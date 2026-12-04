#!/bin/bash
# CPU-only analyses. Each writes a text table to $WELFARE_OUT/analysis/. See README.md for the figure/table each one feeds.
source "$(dirname "$0")/env.sh"; A="$REPO/analysis"; R="$WELFARE_OUT/analysis"; mkdir -p "$R"; CL="$O/mech"
py() { local out="$1"; shift; echo "[analysis] $out"; env "$@" > "$R/$out" 2>&1 || echo "[analysis] FAILED $out"; }
py zero_sum_contests.txt              python3 "$A/zero_sum_contests.py"
py judged_viewpoint_flips.txt         SR_K1=1 python3 "$A/judged_viewpoint_flips.py"
py numeric_rating_flips.txt           python3 "$A/numeric_rating_flips.py"
py end_conversation_choice.txt        python3 "$A/end_conversation_choice.py"
py dialogue_judged_effects.txt       python3 "$A/dialogue_judged_effects.py"
py dialogue_numeric_ratings.txt       python3 "$A/dialogue_numeric_ratings.py"
py dialogue_contest_and_name_patching.txt python3 "$A/dialogue_contest_and_name_patching.py"
py bystander_control.txt              python3 "$A/bystander_control.py"
py generation_patch_depth.txt         python3 "$A/generation_patch_depth.py" all
py valence_bundle_patching.txt        python3 "$A/valence_bundle_patching.py" carriers
py valence_bundle_zero_sum.txt        python3 "$A/valence_bundle_patching.py" zs
py shared_self_direction_summary.txt  python3 "$A/shared_self_direction_summary.py"
py story_heads_summary.txt            python3 "$A/story_heads_summary.py"
py route_and_serial_summary.txt       python3 "$A/route_and_serial_summary.py"
py natural_necessity_sufficiency.txt  python3 "$A/natural_necessity_sufficiency.py"
py meter_summary_set1.txt             BM_MIN=1.0 python3 "$A/meter_summary.py"
py meter_summary_set2.txt             BM_MIN=1.0 BM_SET=2 python3 "$A/meter_summary.py"
py meter_summary_sampled_set1.txt     BM_MIN=1.0 BM_GEN=1 BM_GLOB=/meter_sampled_set1_*.json python3 "$A/meter_summary.py"
py meter_summary_sampled_set2.txt     BM_MIN=1.0 BM_SET=2 BM_GEN=1 BM_GLOB=/meter_sampled_set2_*.json python3 "$A/meter_summary.py"
py meter_depth.txt                    python3 "$A/meter_depth.py"
py meter_failures.txt                 python3 "$A/meter_failures.py"
py real_conversation_binding.txt      BW_SET=persona python3 "$A/real_conversation_binding.py"
py real_conversation_binding_named.txt BW_SET=persona_named BW_PFX=real_named python3 "$A/real_conversation_binding.py"
py real_conversation_regenerated.txt  BW_SET=persona BW_PFX=real_rewritten_persona python3 "$A/real_conversation_binding.py"
py name_knowledge_dissociation.txt    python3 "$A/name_knowledge_dissociation.py"
py reset_named.txt                   python3 "$A/reset_summary.py" $(ls $CL/reset_real_named_*.json 2>/dev/null | grep -v '\.s[0-9]*of')
py reset_persona.txt                 python3 "$A/reset_summary.py" $(ls $CL/reset_real_persona_*.json 2>/dev/null)
py reset_named_80heads.txt           python3 "$A/reset_summary.py" $(ls $CL/reset_qs80_real_named_*.json 2>/dev/null)
py reset_generated_designed.txt      python3 "$A/reset_generated_designed.py" $(ls $CL/reset_sampled_set1_*.json $CL/reset_sampled_set2_*.json 2>/dev/null)
py reset_generated_real.txt          python3 "$A/reset_generated_real.py" $(ls $CL/reset_sampled_real_persona_*.json $CL/reset_sampled_real_named_*.json 2>/dev/null)
py reset_closure.txt                 python3 "$A/reset_closure.py" $(ls $CL/reset_set1_*.json $CL/reset_qheads40_*.json $CL/reset_qheads80_*.json 2>/dev/null)
py reset_closure_sampled.txt         python3 "$A/reset_closure.py" -g $(ls $CL/reset_sampled_set1_*.json $CL/reset_sampled_qheads40_*.json $CL/reset_sampled_qheads80_*.json 2>/dev/null)
py reset_circularity.txt             python3 "$A/reset_circularity.py"
py reset_circularity_subspace.txt    CS_PFX=reset_subspace_circularity python3 "$A/reset_circularity.py"
py reset_circularity_diffbasis.txt   CS_PFX=reset_diffbasis_circularity python3 "$A/reset_circularity.py"
# all values behind the figures and tables (run outputs + the tables above): $WELFARE_OUT/analysis/paper_values.json
py paper_values.log                  python3 "$REPO/results_summary/make_paper_values.py" "$R/paper_values.json"
