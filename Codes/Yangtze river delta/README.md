# Yangtze River Delta

Section 2 uses 69 links and three sources, an MPC horizon of 10, 70-step exploration blocks and ridge weight 0.0001. The 50 training cases each use 20,000 transitions per policy. The ten reported budgets range from 2,000 to 20,000. Each joint-MPC checkpoint includes the last 1,000 transitions. Each policy uses the same 500 test paths of 100 steps.

## Network settings

`network/model.json` lists the graph, admissible matrix positions, nominal matrices, perturbation laws, conservation constraints and cost weights. The eight input columns correspond to links 52–54, 60–61 and 20–22 in source order. Each source shares one input across all its entry links.

The `conditional_discrete` law in `delta_A` draws mode k from `values` with the matching `probabilities`. Initialize each conditional matrix A_k to A^star. In `delta_A.A_k`, a triple [i,j,value] sets entry (i,j) of every matrix indexed by the block's k list. This representation preserves the original floating-point values, including the nominal atom with probability 0.10.

The perturbation is `delta_A = (A_k - A^star) + (A_k - I) diag(eta)`. At `eta.zero_at_k` (k = 0), eta is zero. Otherwise, each column in `J` independently draws one centered value from the three-point `discrete` law in its `eta.groups` entry. Columns in `J_0` have zero residual since their variation is included in A_k. They retain their positions in the common random stream and checkpoint signature. There are 38 independent residuals and 31 columns with zero residual.

The `uniform` law in `delta_B` draws three independent source perturbations on [-2, 2], [-0.5, 0.5] and [-0.5, 0.5] in source order. The bounds are given by `lower` and `upper`, with L = I.

`../model.py` loads the network and simulates trajectories. `../stochastic_mpc.py` builds the oracle, converts fitted moments to quadratic objectives and solves the control QPs. `build_controller` accepts a `GlobalMomentFit`. `build_xing_controller` converts the Xing estimates to the same coordinates. Use `plan(x)` for one state and `plans(states)` for a batch. Both use the shared `ActiveSetPolicy`. The shared interval checker in `../assumption_verification.py` reconstructs the conditional moments and the oracle cost blocks from the JSON.


## Table 4 reference data

`network/yangtze_50train_50test.npz` stores the five design fields. `results/yangtze_50train_50test_results.npz` stores the two reference results for the 70-step exploration blocks in Table 4. Keep both files when clearing generated outputs. The following archive comparisons apply when you pass `--verify`.

- `../experiment_design.py` checks the training and test starts, test seeds and test length before creating or reusing the design. Standalone Xing runs use the same check.
- `run_xing_mals.py` checks per-step training regret for all 50 starts and ten budgets, including cached groups. It looks up `xing_mals_projected` in `methods` and divides the sum of the ten paired cost differences by the total budget.
- `run_plot.py` checks the test paths and all 500 oracle cost totals before computing the paired comparison.

The checks use the Wheatstone tolerances. Starts, seeds and test length must match exactly. The relative tolerance is 1e-11 for both numerical comparisons. Absolute tolerances are 1e-8 for Xing regret and 1e-7 for oracle costs.

| Folder | Field | Shape | Meaning |
| --- | --- | --- | --- |
| `network/` | `training_initial_states` | 50 × 69 | One row per training case |
| `network/` | `test_initial_states` | 50 × 69 | One row per test start |
| `network/` | `test_seeds` | 50 × 10 | Ten paired paths for each test start |
| `network/` | `test_steps` | scalar | 100 steps per path |
| `network/` | `methods` | 3 | `mean_only`, `xing_mals_projected`, `joint_moment` |
| `results/` | `oracle_costs` | 50 × 10 | Total true joint-moment oracle cost on each primary test path |
| `results/` | `training_regret_per_step` | 50 × 10 × 3 | Training case, budget, method |

The ten budgets run from 2,000 to 20,000 transitions in increments of 2,000. For Xing, each budget is split equally across ten trajectories. Regret is already per step. Divide the average of `oracle_costs` by `test_steps` to obtain the oracle cost per step of 28,897.02.

The design arrays and oracle costs come from the archived `design.npz` with `primary_oracle_cost[1]` selected for the true joint moments. The reference regret values were matched by training case and budget from the archived MPC and Xing results. Each method writes its own checkpoint metrics. The plotting stage combines the three runs at the ten common budgets.

## Reproduction

Use the shared runtime in `../requirements.txt` for a new environment. The local requirements file records the original network-specific dependencies. From this folder use the following commands.

```sh
python3 -m pip install -r ../requirements.txt
python3 run_assumption_verification.py --high-precision
python3 run_mean_only_mpc.py
python3 run_joint_moment_mpc.py
python3 run_xing_mals.py
python3 run_plot.py comparison --source run
python3 run_ablation.py
```

The six scripts use the shared stage functions from the parent directory. The ablation consumes completed Joint-moment MPC cases and produces the second PDF. To run all stages with the default assumption checks and the archived reference checks, use `python3 ../experiment.py . all --verify`. The ordinary runs need only the model and experiment settings.

Use `python3 run_plot.py --source note` for both historical figures. New outputs live in `results/runs/<signature-prefix>/`. They have separate subdirectories for each policy and the ablations. Rerun the same command to resume compatible cases. See the [shared guide](../README.md) for additional details.
