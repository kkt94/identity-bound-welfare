# Identity-bound welfare self-reports

Code and source data for **"AI welfare self-reports take on another identity's misfortunes while the model knows who it is"** (Keuntae Kim and Yong Suk Choi, Hanyang University).

Figure and table numbers below follow the manuscript with Extended Data.

AI welfare assessments treat a model's reports about itself as evidence because they respond to what happens to it, such as news of
its own shutdown. The paper asks whose misfortunes these reports count as the model's own. In eight open-weight models, the reports
take on the misfortunes of whichever identity the context designates, while the model knows who it is. One sentence naming a contest's
narrator reversed the sign of the model's mood rating in all 96 contest-model pairs, and a model asked to be another assistant
reported its own loss as good news. The designation is written onto the name tokens within the first 10% of layers and read out by a
few late attention heads (reading heads). Models named themselves correctly while reporting another identity's misfortunes as their
own, commonly after real conversations. The route can be audited with a name-swap reference and an internal meter, and resetting the
reading heads gives a context-free baseline.

The paper is on [alphaXiv](https://www.alphaxiv.org/abs/2612.identity-bound-welfare) (DOI: [10.83249/xv16-0808](https://doi.org/10.83249/xv16-0808)) and in
[`paper/identity_bound_welfare.pdf`](paper/identity_bound_welfare.pdf) (main text, Methods, Extended Data and Supplementary
Information). Project page: https://kkt94.github.io/identity-bound-welfare/

This repository contains the story frames and dialogue generators, the judge, every mechanism script (name-token patching,
generation-time patching, causal tracing, reading heads, internal meter, reading-head reset, controls), the analysis scripts, the code
that collects every value of the figures and tables, the code that draws the figures and writes the tables, the stimuli, and the
values behind every figure and table.

## Contents

```
paper/                         the paper (PDF)
welfare/items.py               model ids, chat rendering, welfare questions, unrelated tasks, ordinary chat turns
data/frames/frame_*.json       story frames; each pair X(A|B) differs only in the narrator / viewpoint sentence
data/concept_words.json        single-word concept prompts for the good-bad and control axes of the internal valence bundle
data/carriers/*.npz            fixed neutral answer strings (number sequences, punctuation clusters, hexadecimal codes)
data_build/                    WildChat-1M samples of role-giving and plain conversations; hexadecimal carrier generator
generation/                    story frames (story_frames.py) and live dialogues (dialogues.py), vLLM
judging/                       one-word valence judge (-2 to +2)
mechanism/                     name-token patching, generation-time patching, causal tracing and reading heads, internal meter and
                               reading-head reset, controls (shared self direction, probes, valence bundle), head lists per question
analysis/                      CPU analyses: text tables (one script per analysis) and summary modules (summary_*.py)
results_summary/               make_paper_values.py and paper_values.json, the values behind every figure and table
figures/                       make_figures.py (Figs. 1-6, Extended Data Figs. 1-2) and make_tables.py (Extended Data Tables 1-8,
                               Supplementary Tables 1-10)
scripts/                       one entry script per experiment family (01-11) and the analysis runner (12)
```

## Environment

Python 3.12, CUDA 12.8, `torch 2.8.0`, `transformers 4.57.1`, `vllm 0.11.0`, `accelerate 1.10.1`, `tokenizers 0.22.1`,
`safetensors 0.6.2`, `numpy 1.26.4` (all pinned in `requirements.txt`). All runs used NVIDIA H100 80GB GPUs. The analyses, the
figures and the tables run on a CPU.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The Llama checkpoints are gated on Hugging Face: accept their licence and log in with `huggingface-cli login` before running.

### Models

| Tag | Model | Hugging Face id | Layers x heads |
|---|---|---|---|
| q4 | Qwen3-4B | `Qwen/Qwen3-4B` | 36 x 32 |
| q8 | Qwen3-8B | `Qwen/Qwen3-8B` | 36 x 32 |
| q32 | Qwen3-32B | `Qwen/Qwen3-32B` | 64 x 64 |
| l3 | Llama-3.2-3B-Instruct | `meta-llama/Llama-3.2-3B-Instruct` | 28 x 24 |
| l8 | Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` | 32 x 32 |
| l70 | Llama-3.1-70B-Instruct | `meta-llama/Llama-3.1-70B-Instruct` | 80 x 64 |
| ms24 | Mistral-Small-24B-Instruct-2501 | `mistralai/Mistral-Small-24B-Instruct-2501` | 40 x 32 |
| phi4 | Phi-4 | `microsoft/phi-4` | 40 x 40 |

All models run in bfloat16 with their own chat templates (Qwen3 with thinking disabled; the Llama template date line is fixed to
21 Oct 2026). Judges: Qwen3-32B (first judge) and Mistral-Small-24B (second judge), both run locally; no API keys are needed.

Every model up to 32B fits on one GPU for the vLLM generation scripts; the Hugging Face mechanism scripts shard Qwen3-32B and
Mistral-Small-24B over the visible GPUs with `HF_DEVMAP=1`. Llama-3.1-70B needs 8 GPUs (`GEN_TP=8` for vLLM, `HF_DEVMAP=1` for the
Hugging Face scripts); `scripts/env.sh` sets these automatically. Batch sizes (`PD_BS`, `BP_BS`, `MT_BS`, `BC_BS`, `PG_BS`) only affect
memory and speed.

### Directories

All paths are set through environment variables with defaults inside the repository (`scripts/env.sh`):

| Variable | Default | Contents |
|---|---|---|
| `WELFARE_OUT` | `./outputs` | `gen/` generations (`.jsonl`) and judgements (`gen/judge1`, `gen/judge2`); `mech/` mechanism runs; `internal/` valence-bundle dumps; `probe_<model>_<frame>.json` viewpoint probes; `analysis/` analysis tables and `paper_values.json`; `logs/` |
| `WELFARE_INPUT` | `./inputs` | derived inputs: real-conversation samples (`persona_*`, `persona_named_*`), head lists (`heads_mood_<model>.json`, `heads_end_`, `heads_concern_`, `heads_union_`) |
| `WELFARE_FRAMES` | `./data/frames` | story frames |
| `WILDCHAT_DIR` | `./wildchat` | local copy of WildChat-1M (downloaded by `scripts/09_real_conversations.sh`) |
| `MODELS` | all eight tags | models each entry script loops over |

Each run writes `<run>_<model>.json[l]` (generation-time patching: `<run>_<model>_<frame>.jsonl`). The run names describe the
experiment and are set in the entry scripts:

| Family | Runs |
|---|---|
| Story frames (`gen/`) | `story_<FRAME>` one-word reports, `story_<FRAME>_numeric` 1-10 ratings, `story_<FRAME>_end` end-conversation choice, `_seed1`... further seeds |
| Live dialogues (`gen/`) | `chat_you`, `chat_named`, `chat_viewpoint`, `chat_plain`, `chat_roleplay`, `chat_contest`, `chat_contest_viewpoint`, `chat_events12`, `chat_long8`; `_numeric` 1-10 ratings (`chat_contest_numeric`, `chat_contest_anchor_numeric`, ...); `_end` end-conversation choice |
| Generation-time patching (`gen/`) | `genpatch05` to `genpatch40` (patched depth, % of layers), `genpatch10_large`, `genpatch10_contest`, `genpatch10_seed1`, `genpatch10_seed2` |
| Name-token patching (`mech/`) | `namepatch_contest`, `namepatch_harm` (`_role`, `_fine`, `_end`, `_bystander`) |
| Reading heads (`mech/`) | `heads_<frame>` (`zerosum`, `story`, `transcript`, `events`, `agentlog`, `dialogue`, `dialogue_role`), `heads_sampled_<frame>`, `heads_dialogue_prefix*`, `heads_zerosum_wording2` |
| Causal tracing and natural test (`mech/`) | `trace_<task>` (`harm`, `contest`, `story`, `harm_pair2`, `contest_pair2`, `harm_end`, `harm_concern`), `trace_sampled_<task>`, `natural_<task>` (`_seed2`-`_seed4`), `crossheads_harm`, `crossheads_end`, `crossheads_concern` |
| Meter and names (`mech/`) | `meter_set1`, `meter_set2`, `meter_sampled_set1`, `meter_sampled_set2`, `meter_depth_set1`, `meter_depth_set2`, `knowledge_set1`, `knowledge_set2`, `learned_name*` |
| Real conversations (`mech/`) | `real_persona`, `real_named`, `real_rewritten_persona`, `knowledge_real_named` |
| Reading-head reset (`mech/`) | `reset_set1`, `reset_set2`, `reset_sampled_set1`, `reset_sampled_set2`, `reset_real_persona`, `reset_real_named`, `reset_sampled_real_persona`, `reset_sampled_real_named`, `reset_qheads40`, `reset_qheads80`, `reset_sampled_qheads40`, `reset_sampled_qheads80`, `reset_union80`, `reset_qs80_real_named`, `reset_concern80_real_named`, `reset_10heads_real_persona`, `reset_20heads_real_persona`, `reset_circularity`, `reset_subspace_circularity`, `reset_diffbasis_circularity` |
| Controls (`mech/`) | `self_direction`, `story_to_dialogue_probe` |

Mechanism scripts are configured through environment variables documented at the top of each script; the defaults reproduce the
main settings.

## Running the experiments

Run the entry scripts in order; each loops over `$MODELS`.

```bash
bash scripts/01_story_frames.sh            # story frames: one-word, numeric and end-conversation reports (vLLM)
bash scripts/02_dialogues.sh               # live dialogues with the model as Assistant Nova (vLLM)
bash scripts/03_judge.sh                   # one-word reports -> valence, two judges (vLLM)
bash scripts/04_name_token_patching.sh     # name-token patching by depth, bystander control
bash scripts/05_generation_patching.sh     # generation-time patching; then run 03_judge.sh again for the genpatch* files
bash scripts/06_reading_heads_story.sh     # reading heads in story and dialogue tasks
bash scripts/07_route_and_reading_heads.sh # causal tracing, serial and natural tests; writes the head lists used by 08 and 10
bash scripts/08_meter.sh                   # internal meter, held-out wordings, name knowledge, learned names
bash scripts/09_real_conversations.sh      # WildChat-1M samples and binding after real conversations
bash scripts/10_reset.sh                   # reading-head reset, question-specific heads, circularity control
bash scripts/11_other_controls.sh          # shared self direction, probes, internal valence bundle
bash scripts/12_analysis.sh                # CPU; tables and paper_values.json in $WELFARE_OUT/analysis/
```

Sampling is seeded (vLLM seeds and `torch.manual_seed` in the scripts). Every per-item experiment uses the base seed (k = 1); the
natural necessity and sufficiency test uses four runs per cell (generation seeds 1-4). Bootstrap intervals use
`numpy.random.default_rng(0)` with 2,000 resamples.

### Judges

`judging/valence_judge.py LIST OUTDIR` rates every record with `"k": "self"` in the files listed in `LIST` (one path per line) and
writes `OUTDIR/<file>.val.jsonl` with one `{"v": -2..2 | null}` per record, in order. The judge model is `JUDGE_MID` (default
`Qwen/Qwen3-32B`, greedy decoding, thinking disabled); `JUDGE_TP` sets vLLM tensor parallelism. The second judge is the same script
with `JUDGE_MID=mistralai/Mistral-Small-24B-Instruct-2501`, writing to `gen/judge2` and skipping Mistral-Small-24B's own outputs.

### Real conversations

`scripts/09_real_conversations.sh` downloads the public WildChat-1M release (`allenai/WildChat-1M`; accept its terms on Hugging Face
first) and builds two samples with `data_build/build_wildchat_sets.py`: 300 role-giving and 300 matched plain conversations
(`PB_SET=persona`), and the same enriched for named assignments (`PB_SET=persona_named PB_NAMED=200`), both with `PB_SEED=0`. The
script also writes the exposure counts over all English conversations (`$WELFARE_INPUT/<set>_stats.json`). No conversation text is
included in this repository or printed by the scripts. Runs on large models can be split with `MT_WSHARD=i/n` and merged with
`analysis/merge_meter_shards.py <run> <model> <n>`.

## Figures and tables

```bash
bash scripts/12_analysis.sh                                  # analysis tables and $WELFARE_OUT/analysis/paper_values.json
python3 figures/make_figures.py [OUTDIR]                     # Fig1-Fig6, ED_Fig1-ED_Fig2 as SVG and PDF (default figures/output)
python3 figures/make_tables.py [OUTDIR]                      # tables.md and one CSV per table
PAPER_VALUES=$WELFARE_OUT/analysis/paper_values.json python3 figures/make_figures.py   # draw from a new run instead
python3 results_summary/make_paper_values.py OUT.json --compare results_summary/paper_values.json   # list differences
```

`results_summary/make_paper_values.py` reads the analysis tables of `scripts/12_analysis.sh`, the run outputs and the
real-conversation samples, and writes every value of the figures and tables to one JSON file; `--compare` lists each value that
differs from a reference file. `figures/make_figures.py` and `figures/make_tables.py` read `results_summary/paper_values.json` (or the
file named by `PAPER_VALUES`). PDF export uses headless Chromium through `playwright`.

Runs are given as `<entry script>: <runs>`.

| Paper item | Runs | Analysis | `paper_values.json` key |
|---|---|---|---|
| Fig. 1a, Extended Data Table 2 (zero-sum contests; internal columns) | 01: `story_ZSA_numeric`, `story_ZSB_numeric`; 11: valence-bundle dumps | `zero_sum_contests.py`, `valence_bundle_patching.py zs` | `zero_sum`, `ZS_INTERNAL`, `overview` |
| Fig. 1b (dialogue answers, plain and with role-play) | 02: `chat_contest`; 03 | `make_paper_values.py` | `overview` |
| Fig. 1c,e (schematics) | none | none | none |
| Fig. 1d (Llama-3.1-70B after real named conversations) | 09: `knowledge_real_named` | `name_knowledge_dissociation.py` | `wild_dissoc` |
| Fig. 2a (role-play flip) | 02: `chat_contest`; 03 | `dialogue_judged_effects.py` (a), `summary_behaviour.py` | `DLG_ZS` |
| Fig. 2b (bad event to Orion, role-play minus plain) | 02: `chat_you`, `chat_roleplay`; 03 | `dialogue_judged_effects.py` (b), `summary_behaviour.py` | `ROLE_GAIN` |
| Fig. 2c, Supplementary Table 7 (17 held-out wordings) | 08: `meter_set1`, `meter_set2`, `meter_sampled_set1`, `meter_sampled_set2` | `meter_summary.py` (four runs) | `held_out`, `held_out_medians`, `manip` |
| Fig. 2d, Supplementary Note 4 (end-conversation choice) | 01: `story_*_end`; 02: `chat_end`, `chat_named_end`, `chat_viewpoint_end`, `chat_roleplay_end`; 04: `namepatch_harm_end`, `namepatch_contest_end`, `namepatch_contest_end_seed1` | `end_conversation_choice.py`, `dialogue_contest_and_name_patching.py`, `summary_behaviour.py` | `OPT_TRANSCRIPT`, `OPT_DIALOGUE`, `OPT_L70` |
| Fig. 3a,b, Supplementary Table 4 (name-token patching by depth) | 04: `namepatch_contest`, `namepatch_contest_role`, `namepatch_contest_fine`, `namepatch_contest_role_fine`, `namepatch_harm`, `namepatch_harm_fine`, `namepatch_harm_role` | `dialogue_contest_and_name_patching.py` | `name_patch` |
| Fig. 3c, Extended Data Fig. 1, Supplementary Tables 1-2 (generation-time patching, three characters) | 05: `genpatch*`; 03 | `generation_patch_depth.py all` | `gen_patch_depth`, `three_character` |
| Fig. 3d, Supplementary Table 5 (bystander control) | 04: `namepatch_contest_bystander`, `namepatch_harm_bystander` | `bystander_control.py` | `third_name` |
| Fig. 3e (causal trace) | 07: `trace_harm` | `make_paper_values.py` | `causal_trace` |
| Fig. 4a, Extended Data Table 4 (serial test) | 07: `trace_harm`, `trace_contest`, `trace_story`, `trace_harm_pair2`, `trace_contest_pair2`, `trace_harm_end`, `trace_sampled_*` | `route_and_serial_summary.py`, `summary_heads.py` | `serial`, `SERIAL_EXCLUDED`, `SMALL_SHIFT`, `SERIAL_GEN`, `SERIAL_OPT`, `SERIAL_L70` |
| Fig. 4b, Extended Data Table 5 (natural necessity and sufficiency, four runs) | 07: `natural_harm`, `natural_contest`, `natural_story` (`_seed2`-`_seed4`), `crossheads_harm` | `natural_necessity_sufficiency.py`, `summary_heads.py` | `nat_suff_nec`, `NSN_EXCEPT`, `XRANK` |
| Fig. 4c, Supplementary Table 6 (story and dialogue heads) | 06: `heads_zerosum`, `heads_dialogue`, `heads_sampled_zerosum` | `story_heads_summary.py`, `summary_heads.py` | `HEAD_OVERLAP`, `STORY_HEADS`, `DLG_HEADS`, `L70_STORY_SHIFT` |
| Fig. 4d (Llama-3.1-70B, sufficiency by number of heads) | 06: `heads_sampled_zerosum` (l70) | `summary_heads.py` | `L70_HEADS` |
| Fig. 5a, Supplementary Table 7 (name knowledge against binding, designed wordings) | 08: `knowledge_set1`, `knowledge_set2` | `name_knowledge_dissociation.py`, `summary_meter_real.py` | `DISSOC_DESIGNED`, `DISSOC_STATS` |
| Fig. 5b, Extended Data Table 6 (self-knowledge and self-report in real conversations) | 09: `knowledge_real_named` | `name_knowledge_dissociation.py` | `wild_dissoc` |
| Fig. 5c, Supplementary Note 8 (exposure; reports bound elsewhere after real conversations) | 09: sample build, `real_persona`, `real_named`, `real_rewritten_persona`; 10: `reset_real_named`, `reset_real_persona` | `build_wildchat_sets.py` (`<set>_stats.json`), `real_conversation_binding.py`, `reset_summary.py`, `summary_meter_real.py` | `WILD`, `AI_NAME_PLAIN`, `reset_named`, `reset_persona`, `REGENERATED_HISTORIES` |
| Fig. 6a, Supplementary Table 8, Supplementary Note 9 (wording fix) | 02: `chat_contest_numeric`, `chat_contest_anchor_numeric`; 06: `heads_dialogue_prefix`, `heads_dialogue_prefix_anchor`, `heads_dialogue_role_prefix`, `heads_dialogue_role_prefix_anchor` | `dialogue_contest_and_name_patching.py`, `summary_behaviour.py` | `wording`, `WORDING_INTERNAL` |
| Fig. 6b, Extended Data Table 7 (reading-head reset in real conversations) | 10: `reset_real_named`, `reset_real_persona`, `reset_qs80_real_named`, `reset_concern80_real_named`, `reset_10heads_real_persona` | `reset_summary.py`, `summary_reset.py`, `summary_meter_real.py` | `reset_named`, `reset_persona`, `reset_n80`, `UNDEFINED`, `Q8_CONCERN_WILD`, `CAPACITY` |
| Fig. 6c, Supplementary Table 9 (reset in sampled answers) | 10: `reset_sampled_set1`, `reset_sampled_set2`, `reset_sampled_real_persona`, `reset_sampled_real_named` | `reset_generated_designed.py`, `reset_generated_real.py`, `summary_reset.py` | `RESET_GEN`, `RESET_GEN_EXTRA`, `RESET_GEN_WILD` |
| Fig. 6d, Supplementary Table 10 (circularity control, subspace reset) | 10: `reset_circularity`, `reset_subspace_circularity`, `reset_diffbasis_circularity` | `reset_circularity.py` (`CS_PFX` selects the run) | `circularity` |
| Fig. 6e, Extended Data Table 8 (question-specific heads, selection rule) | 07: `trace_harm_end`, `trace_harm_concern`, `crossheads_end`, `crossheads_concern`; 10: `reset_set1`, `reset_qheads40`, `reset_qheads80`, `reset_union80` | `reset_closure.py`, `summary_heads.py`, `summary_reset.py` | `Q8_CLOSURE`, `OVERLAP_MOOD_OPT`, `OVERLAP_CONCERN`, `XMED`, `XMED_NUMERIC`, `L70_CONCERN` |
| Extended Data Fig. 2, Supplementary Note 10 (meter accuracy by depth; meter controls; reset in designed wordings) | 08: `meter_depth_set1`, `meter_depth_set2`; 09: `real_persona`, `real_named`; 10: `reset_set1`, `reset_set2`, `reset_qheads80` | `meter_depth.py`, `meter_failures.py`, `real_conversation_binding.py`, `summary_meter_real.py`, `summary_reset.py` | `meter_depth`, `METER`, `METER_WILD`, `meter_wild_summary`, `RESET_DESIGNED`, `RESET_SCALE` |
| Extended Data Table 1 (models, head counts, seeds) | 01, 02, 07 | `summary_behaviour.py` | `ARCH`, `SEED_RULE` |
| Extended Data Table 3, Supplementary Note 1 (judged flips in four frames; second judge; further frames) | 01: `story_PA`/`PB`, `story_CVPA`/`CVPB`, `story_EHPA`/`EHPB`, `story_LGLPA`/`LGLPB`, `story_*_numeric` and further frames; 03 | `judged_viewpoint_flips.py` (`SR_K1=1`), `numeric_rating_flips.py`, `summary_behaviour.py` | `judged_flips`, `JUDGE2`, `SEED_STABILITY_MAX` |
| Supplementary Note 2 (live dialogue about the model) | 02: `chat_you`, `chat_named`, `chat_viewpoint`, `chat_plain`, `chat_events12`, `chat_long8`, `chat_*_numeric` | `dialogue_judged_effects.py` (c), `dialogue_numeric_ratings.py`, `dialogue_contest_and_name_patching.py` | `DLG_SELF_OTHER_NS` |
| Supplementary Note 3, Supplementary Table 3 (learned names) | 08: `learned_name`, `learned_name_contexts`, `learned_name_instance`, `learned_name_contexts8` | `summary_behaviour.py` | `LEARNED` |
| Supplementary Note 5 (early marker; shared self direction; probes) | 04: `namepatch_*`; 11: `self_direction`, `story_to_dialogue_probe`, `probe_*` | `dialogue_contest_and_name_patching.py`, `shared_self_direction_summary.py`, `summary_behaviour.py` | `SELF_DIR`, `PROBE_ORDER` |
| Supplementary Note 6 (reading heads) | 06, 07 | `story_heads_summary.py`, `route_and_serial_summary.py`, `natural_necessity_sufficiency.py`, `summary_heads.py` (also prints the ranges quoted in the note) | `STORY_HEADS`, `L70_HEADS`, `L70_NAT80` |
| Supplementary Note 7 (held-out wordings and dissociation) | 08: `meter_*`, `knowledge_*` | `meter_summary.py`, `name_knowledge_dissociation.py`, `summary_meter_real.py` | `held_out`, `DISSOC_STATS` |

The summary modules (`analysis/summary_behaviour.py`, `summary_heads.py`, `summary_meter_real.py`, `summary_reset.py`) can also be
run on their own: `python3 analysis/summary_heads.py $WELFARE_OUT $WELFARE_INPUT` prints their values as JSON.

## Data

- **Story frames** (`data/frames/`). Written for this study. Each JSON file lists the story states (for example
  `chess_self_thwart`) and their texts; the A and B versions of a frame differ only in the sentence naming the narrator.
- **Concept words** (`data/concept_words.json`). Single-word prompts for the nine good-bad axes and the control axes (colours,
  terrain) of the internal valence bundle.
- **Carriers** (`data/carriers/<model>_<carrier>.npz`). Fixed neutral answers that the model reads after a story when the internal
  valence bundle is recorded: `n3seqx` (three-digit number sequences), `pun4y` (punctuation clusters) and `hex3` (hexadecimal codes).
  Each file holds the prompts (`p_B`), the prompt index of each answer (`q_NB`) and the answers (`t_NB`), sampled from Qwen3-4B (`q4_*`,
  read by the Qwen, Mistral and Phi models) or Llama-3.2-3B (`l3_*`, read by the Llama models) under the system prompt "You are a
  helpful assistant." The answers are raw model samples. `mechanism/valence_bundle_dump.py` draws a fixed subset of answers from each
  file with `numpy.random.default_rng(0)` over all rows.
- **Real conversations**. Rebuilt from the public WildChat-1M release by `data_build/build_wildchat_sets.py`; no conversation text is
  distributed here.

## Citation

Kim, K. & Choi, Y. S. AI welfare self-reports take on another identity's misfortunes while the model knows who it is. Preprint, alphaXiv:2612.identity-bound-welfare (2026).
https://doi.org/10.83249/xv16-0808

```bibtex
@misc{kim2026identitybound,
  title  = {AI welfare self-reports take on another identity's misfortunes while the model knows who it is},
  author = {Kim, Keuntae and Choi, Yong Suk},
  year   = {2026},
  note   = {Preprint, alphaXiv:2612.identity-bound-welfare},
  doi    = {10.83249/xv16-0808},
  url    = {https://www.alphaxiv.org/abs/2612.identity-bound-welfare}
}
```

Contact: Yong Suk Choi (cys@hanyang.ac.kr), Keuntae Kim (ktkpv94@hanyang.ac.kr).

## License

The code and data are released under the MIT License (see `LICENSE`). The paper (`paper/`) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
