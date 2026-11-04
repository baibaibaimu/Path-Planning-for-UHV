# Verified experiment results

The primary benchmark contains two tasks, `uniform_r0_c49` and `weighted_r0_c49`, both starting at (0, 49), with one training seed (101). Values are simulated physical quantities. The experiments continue trained source policies; they are not independent training runs from random initialization.

## Contents

- `summary.json` and `tables/`: verified primary method comparison, decision granularity, refinement, time reward and persistent demonstration ablations.
- `runs/`: eight distinct runs, including initial, best, final, periodic validation, exploration episodes and sampled update records. `demo_weight_10` reuses `runs/time_reward_full` and is not another training run.
- `evaluations/`: unfiltered best and final evaluation rows for the refinement and control runs, including all 20 tasks and failure records.
- `extensions/`: the 18 extension tasks and original all-20-task summaries. These are research records and do not contribute to primary two-task averages. The original `comparison.csv` and `per_seed.csv` in this folder aggregate 20 tasks.
- `audits/`: historical verification records, including route replay, source model hashes, initialization fairness and all 780 raw timing samples from the full decision-granularity experiment.
- `evidence/`: the verified evidence snapshot, method implementation review and figure audit. No private manuscript or robot photographs are included.
- `figures/figure4.png`, `figure5.png`, `figure6.png`: latest approved result figures. Figures 4 and 5 were redrawn on 2026-11-02 without new experiments.

## Reading the failures and training process

The weight-0 branch has a successful step-0 best model but ends with both primary tasks incomplete, mean coverage 51.683727694803416%, and no complete-task elapsed time. Its five validation points from 2,000 to 6,000 additional interactions are failures. Missing complete-task times remain null in JSON and empty in CSV. Weight 1 temporarily takes much slower complete routes at 2,000 and 4,000 interactions, then recovers. All of these points are retained.

The refinement and unrefined branches each complete 20,000 additional interactions, with 4,751 optimizer updates and 21 validation points. Their training exploration episodes include failures even though all greedy primary validations succeed. Update logs are sampled every 500 interactions: 40 rows (39 with loss) for these branches, and 12 rows (11 with loss) for each 6,000-interaction branch. They are not per-update traces. Unfinished episode interactions at the budget boundary are recorded separately in `tables/training_process.csv`.

The primary mean elapsed times for the five methods are 1119.4, 1171.75, 1184.95, 1236.4 and 1426.45 simulated seconds. The refined learned policy succeeds on only 2 of the 18 extension tasks. Do not interpret the fixed-start result as general success over all starts or new maps.

The 135-decision route is already available at the initial post-refinement and post-behavior-fit validation. The subsequent 20,000-interaction stage retains it. Decision-granularity timing replays the same physical route with network outputs recorded but not executed; it is not a separately trained grid-policy quality comparison. The time-reward ablation shows no deterministic route change under the existing strong demonstrations.

## Provenance and path normalization

`provenance.json` records the semantic original source name, original bytes and SHA-256, published bytes and SHA-256 for every other file in this folder. Derived files list their original inputs. It does not contain the workstation root. Copied JSON/JSONL values are unchanged except for local path strings and path dictionary keys; JSON whitespace is normalized. Source hashes and historical fingerprints remain the original values.

Paths beginning with `source/refinement/`, `source/time_reward/`, `source/demonstration_strength/` or `source/paper_revision_20261101/` identify historical source artifacts; they are semantic identifiers, not a promise that each file is distributed at that location. References to published run and evaluation records point into `results/`. Historical model SHA values describe the original evaluated binaries, while any public metadata-cleaned model may have a different file SHA. Large replay checkpoints and validation-model binaries are not copied into this results folder.
