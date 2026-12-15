# Wheatstone bridge

Section 1 uses five links and two sources, an MPC horizon of 5, six-step exploration blocks and ridge weight 0.001. Each of the 50 training cases has 5,000 transitions and ten checkpoints. The policies share 500 held-out paths of 50 steps.

## Network settings

`network/model.json` numbers the vertices in Fig. 1 from 1 to 4, starting with the two source vertices and ending with the sink. The state links follow the figure labels.

The `discrete` law in `delta_A` draws a single scalar xi from `values` with the matching `probabilities`. The whole matrix shares that draw through `delta_A = xi * D`.

The `linear_transform_of_uniform` law in `delta_B` draws independent z1 and z2 on the intervals in `lower` and `upper`, both [-1, 1]. The two entries of `L z` are z1 and 0.3 times (z1 + z2). They are correlated because both depend on z1.

`../stochastic_mpc.py` constructs the reduced objectives and solves the control QPs. The two MPC estimators pass their coefficients and basis in a `ReducedMomentFit`. The shared `build_xing_controller` checks the Xing noise operators against the raw second moment before constructing the policy. The oracle, both learned controllers and the Xing policy all use `Controller.plan` or `Controller.plans` and the shared `ActiveSetPolicy`. The simulation applies the first move of each plan.

The active-set solver works directly with the quadratic objective and the lower and upper bounds on each split. It groups states with the same active bounds and checks the projected gradient of each solution. During training, each method starts the next solve with its own shifted plan. Each new fit gets a fresh solver so cached coefficients stay with their original cost matrix.

## Reference data

`network/wheatstone_50train_50test.npz` contains training and test starts, test seeds and length, and method order. `results/wheatstone_50train_50test_results.npz` contains the paired oracle costs and per-step training regret in the method order given in the network file. Use `--verify` for archive checks. All three methods use the relative Euclidean error of the same 11 coefficients, with nine state coefficients and one demand mean per source.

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

Use `python3 run_plot.py --source note` for both reference figures. New outputs live in `results/runs/<signature-prefix>/`. They have separate subdirectories for each policy and the ablations. Rerun the same command to resume compatible cases. See the [shared guide](../README.md) for additional details.
