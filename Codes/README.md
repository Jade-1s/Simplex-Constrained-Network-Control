# Numerical experiments

Use one Python implementation for networks with different graph sizes, source counts, outlet counts and supported noise laws. The network directory can live outside this repository. The only required input file for a new run is `network/model.json`. A fresh run generates starts, random streams, paired oracle costs, fitted models, summaries and figures.

## Add a network

Run these commands from `Codes` with Python 3.10 or later. Start with a copy of the Wheatstone bridge model in a new directory.

```sh
python3 -m pip install -r requirements.txt
mkdir -p MyNetwork/network
cp -n "Wheatstone bridge/network/model.json" MyNetwork/network/model.json
```

Edit `MyNetwork/network/model.json` for your network using the [model schema](#model-schema), then validate the configuration.

```sh
python3 experiment.py MyNetwork check
```

The `check` command validates the model and settings and prints dimensions, budgets, the numerical mode and the exploration block length. It does not start an experiment, solve an LMI or write results.

For a short initial run you can put this optional file at `MyNetwork/experiment.json`.

```json
{
  "training_count": 2,
  "test_count": 2,
  "paths_per_start": 2,
  "test_steps": 20,
  "checkpoints": [50, 100],
  "xing_trajectories": 2
}
```

Run a complete study, or choose only the stages you need.

```sh
python3 experiment.py MyNetwork all
```

| Stage | Example command | Inputs and outputs |
| --- | --- | --- |
| Check | `python3 experiment.py MyNetwork check` | Validate graph, disturbances and settings |
| Assumptions | `python3 experiment.py MyNetwork assumptions` | Three Booleans, with diagnostics for inconclusive certification |
| Mean-only MPC | `python3 experiment.py MyNetwork mean` | Paired training, held-out tests and per-start metrics |
| Joint-moment MPC | `python3 experiment.py MyNetwork joint` | Also save the observed trajectory and joint moments |
| Xing MALS | `python3 experiment.py MyNetwork xing` | Independent open-loop experiment with N paths per policy |
| Comparison | `python3 experiment.py MyNetwork plot comparison --source run` | Requires all three policy summaries, writes CSV and PDF |
| Ablation | `python3 experiment.py MyNetwork ablation` | Requires completed joint training, refits three alternatives and renders the PDF |
| Both PDFs | `python3 experiment.py MyNetwork plot --source run` | Reads completed runs without training |

`all` runs the assumptions, mean-only, joint, Xing, comparison and ablation stages in that order. Read the assumption results before interpreting any performance guarantee. The Boolean diagnostics do not suppress the remaining numerical experiments. A standalone ablation never starts missing MPC runs. No network-specific Python file or historical NPZ is required. For the paper networks, the six existing scripts are shortcuts to these same stage functions.

## Model schema

Let n be the number of links, S the number of controlled sources and m the total number of entry links. Link and matrix indices in JSON start at one. Conditional mode IDs start at zero. The ordered edge list determines the state order. Repeated endpoints are allowed for parallel links.

| Required field | Meaning |
| --- | --- |
| `G.E` | Ordered pairs [tail, head] |
| `V_src`, `V_out` | Ordered source vertices and vertices with external discharge. Each controlled source has at least two distinct entry links. |
| `A^star`, `b^star` | Nonnegative nominal n by n state matrix and S source means. Each source has one shared random demand. |
| `delta_A`, `delta_B` | Explicit laws described below |
| `Q`, `R`, `P_f` | Nonnegative diagonal entries, in vectors of lengths n, m and n |
| `N_h`, `N_blklen`, `lambda` | Positive MPC horizon, positive exploration block length and positive ridge weight |

| Derived field | Default when omitted |
| --- | --- |
| `G.V` | Vertices appearing in G.E |
| `E_ent` | All outgoing links of each source, in source order and then edge order. Supply this field for a specific selection or ordering. |
| `P` | Diagonal and adjacent-link positions of A, ordered by current column and then receiving row |
| `B^star` | Entry unit vectors multiplied by the source means |
| `Y_A` | One unit of weight per link. Supply this vector when physical conservation uses unequal weights. |
| `S_A`, `Z_A` | Columns ending outside V_out, and the weights of those columns. The constraint is Y_A A S_A = Z_A. |
| `disturbance_assumptions` | Independent draws across time and independence of the state and source disturbances |

Explicit redundant fields must agree with the graph and the chosen entry order. The model checks dimensions, support, nonnegativity, probabilities, the expected state matrix and weighted conservation. Use a system with finite, positive reference costs and nonzero reference moment norms for the relative metrics.

### Noise laws

- `delta_A.distribution = "discrete"` uses A(t) = A^star + xi D. Supply a square `D`, scalar `values` and matching `probabilities`. Set D to zero and use a single atom at zero for deterministic dynamics.
- `"conditional_discrete"` uses mode IDs `values` and `probabilities`. Initialize A_k to A^star. Each `A_k` block gives a `k` index or list and `entries` of the form [row, column, value]. The optional `eta` object adds (A_k − I) diag(eta) with conditionally independent centered finite discrete variables. Its `zero_at_k` identifies the mode without column shocks. Set `independent_given_k` to true. Each group supplies `J`, optional `J_0`, `distribution` equal to `"discrete"`, `values` and `probabilities`. Unlisted and J_0 columns have zero residual. See the Yangtze JSON for a full example.
- `delta_B.distribution = "uniform"` takes S independent centered draws with bounds `lower` and `upper`. Set `independent_uniform_draws` to true. The optional L equals the identity.
- `"linear_transform_of_uniform"` uses the same independent draws with a required S by d loading matrix `L`, where d is the number of intervals. This permits correlations between sources. The entire support of b^star + L z must be nonnegative.

Other noise families, temporal dependence and arbitrary input constraints require a model extension. A valid schema alone does not establish controllability, stability, convergence or adequate excitation.

## Experiment settings

Omitting `experiment.json` selects 50 training starts, 50 test starts, ten paths per test start, 50 test steps, checkpoints from 500 to 5,000 by 500, one Xing trajectory and one worker. Initial states are independently uniform on [0, 10] in each coordinate. Seed constants live in `experiment_settings.py`.

- `checkpoints` lists strictly increasing training transition counts. Its last value is the training horizon. Optional `budgets` selects the common reporting and ablation checkpoints and must include the final checkpoint. By default it uses all checkpoints.
- `xing_trajectories` is any positive integer N dividing every reporting budget. For a budget B each path contributes B/N transitions. The runner adds each path's cost minus its own paired oracle cost and divides the total by B.
- `training_count`, `test_count`, `paths_per_start` and `test_steps` are positive integers. `jobs` sets a default limit for parallel starts. The sparse Xing default caps this at two. Ablation also limits concurrency according to the available memory estimate.
- `name` is an optional identifier for reference archive and paper figure names. It has no effect on the estimator or controller.
- **The only numerical mode setting is `mode`.** Leave it out for automatic selection. Set it once to `"dense"` or `"sparse"` only if needed. When p is the number of supported coefficients, the default uses dense algebra if one square double-precision matrix with p(p+1)/2 rows would occupy at most 32 MiB. This is a heuristic for one array. Large fits still require substantial memory. Xing bounds its explicit designs separately.

The numerical mode governs the joint ADMM factorization, Xing storage and covariance-gradient representation. The graph, noise, block length, estimator constraints, tolerances and sample budgets are unchanged by a mode override. Every proposed estimator uses the augmented observable coordinates. Small two-outlet networks with a scalar shock can use a compact box QP. Other models use one simplex per source. Both representations enforce the same physical split constraints. The LMI strategy is chosen from the dimensions of the stability test.

## Runs, checkpoints and verification

Fresh outputs go under `results/runs/<signature-prefix>/`. Each run includes `design.npz`, independent `mean_only/`, `joint_moment/` and `xing_mals/<mode>/` outputs, a comparison CSV and PDF, and `ablation/` for the four identification groups. Each ablation fit uses a separate group, case and budget file. The ablation summaries and PDF live in `ablation/prefixes/`. Published figures keep their paper filenames. Other networks use `comparison.pdf` and `ablation.pdf`.

The signature covers the complete model, protocol, seeds, numerical mode, observable basis, oracle and metric version. A change to the block length, ridge or budgets selects a separate directory. The comparison also checks the full signature, coefficient metric, block length, ridge, initial state IDs, budgets and paired oracle costs. Old checkpoints outside the current layout are left untouched.

The same command resumes compatible runs. Compact training is stored per case. Full-split training records segments and periodic solver snapshots. The ablation reads one complete path per case, assembles cumulative statistics once for (iv) and (v), and preserves ADMM state at warm-start boundaries. Factorization restarts store the iterate and equality multipliers before an iteration. NumPy float64 is the default. Optional PyTorch acceleration is available for the standalone ablation through `--device cpu` or `--device mps` when a compatible build is installed.

Append `--verify` to check the reference initial states, test seeds, test length and oracle costs. Xing also checks training regret. Use `plot --source note` to render the reference CSVs directly. All three Wheatstone methods measure first-moment error in the Euclidean norm of the coefficient vector, with one demand coefficient per source.

| Preset | Training steps | Block | Checkpoint spacing | Reporting spacing | Xing N | Test steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wheatstone bridge | 5,000 | 6 | 500 | 500 | 1 | 50 |
| Yangtze river delta | 20,000 | 70 | 1,000 | 2,000 | 10 | 100 |

## Shared modules

| Module | Responsibility |
| --- | --- |
| `experiment.py` | Common stage dispatch and thread limits |
| `experiment_settings.py`, `experiment_design.py`, `experiment_results.py` | Protocol, paired samples, identifiers, archive validation and atomic output |
| `model.py`, `moment_coordinates.py` | Network and simulation, coefficient layouts, symmetric coordinates and operator maps |
| `proposed_moment_identification.py`, `covariance_subspace.py` | Structured ADMM and adaptive covariance subspaces |
| `stochastic_mpc.py`, `mpc_training.py` | Prediction costs, active-set QPs, shared online training and evaluation |
| `xing_mals.py`, `xing_experiment.py` | Input schedule, open-loop paths, MALS and paired multi-path evaluation |
| `ablation.py`, `moment_evaluation.py` | Refit alternatives on common observations and check moment errors |
| `assumption_verification.py` | Reachability, stability, LMI and interval checks |
| `plot_comparison.py`, `plot_ablation.py` | Validated summaries and PDF figures |

For deterministic unit checks from `Codes`, use `python3 -m unittest test_networks`. The tests use a temporary directory and synthetic networks. They cover alternative source counts, both noise types, changes to signatures, invalid input, feasibility, moment packing, incremental statistics, blocked gradients and nonfinite errors.

## Python interfaces

The shared `model.py` loads the network, draws disturbances and simulates trajectories. The shared `stochastic_mpc.py` builds the oracle and fitted objectives, handles the split constraints and solves both single-state and batched control problems. It reads the dimensions and source groups from the supplied configuration. The same Python process can construct controllers for both networks.

From the `Codes` directory, the following example builds each stochastic oracle and computes one plan.

```python
import numpy as np
from model import NetworkConfig
from stochastic_mpc import build_controller, build_oracle_data

for folder in ("Wheatstone bridge", "Yangtze river delta"):
    net = NetworkConfig(f"{folder}/network/model.json")
    oracle = build_controller(net, build_oracle_data(net))
    plan = oracle.plan(np.ones(net.n))
    first_split = plan[0]
```

| Interface | Wheatstone bridge | Yangtze River Delta |
| --- | --- | --- |
| `NetworkSimulation(net)` | Five-link dynamics | 69-link dynamics |
| `build_oracle_data(net)` | Augmented quadratic cost matrix | True first and raw second moments in a `GlobalMomentFit` |
| Fitted model for `build_controller(net, fit, joint=...)` | `ReducedMomentFit(mean, basis, raw_moment)` | `GlobalMomentFit(modes, transition, demand_means, supports, raw_moment)` |
| `build_xing_controller(net, fit, solver, ...)` | Include `basis=net.reduced_basis` for the independent cost check | Use the full split support from the Xing solver |
| `Controller.plan(x)` | Plan of shape `(5, 2)` | Plan of shape `(10, 8)` |
| `ActiveSetPolicy.solve(states)` | Flat plans and active lower and upper bounds | Flat plans and active nonnegativity constraints on three source simplices |

For estimated models, set `joint=False` to use only the first moments. Set `joint=True` and provide the raw second moments for joint-moment MPC. Each fit has its own active-set cache. `plan(x)` and `plans(states)` both accept a warm start through `initial=`. The batch interface returns one plan per state. `NetworkSimulation.controller` forwards the supplied fit to `build_controller`. The simulation also exposes the cached true model or objective as `oracle_fit`.

The shared simulation provides `draws`, `successors`, `stage_cost`, `open_loop` and `rollout`. The experiment drivers choose the policy and assemble test disturbances with the path axis first and the time axis second. The simulation applies the splits and accumulates costs.

## Assumption checks

From either network directory, install its requirements and run `python3 run_assumption_verification.py`. The command reads `network/model.json` and prints one JSON object with three Boolean values. It does not train a controller or require experiment results.

| Key | Test in the shared module |
| --- | --- |
| `Assumption 2` | Check full rank of the reachable subspace generated by the nominal state matrix and the source-wise tangent directions of the nominal input matrix. A modular full-rank witness suffices. Integer elimination handles inconclusive modular results. |
| `Assumption 3.1` | Check that the nominal spectral radius is below one. High-precision mode checks a positive vector v and A v < v with rational arithmetic. |
| `Assumption 3.2` | Seek a common quadratic contraction for two oracle MPC trajectories driven by the same noise. The default mean-square contraction rate is 0.98. |

Run `python3 run_assumption_verification.py --high-precision` for the stronger checks in either network folder. It prints the three Boolean values to standard output, writes interval diagnostics to standard error and exits with a nonzero status if any check fails.

For Python use, call `verify_assumptions(net, rate=0.98, high_precision=True)` with a `NetworkConfig`. The default is `high_precision=False`. To inspect one solution, use the following calls in the shared directory.

```python
from assumption_verification import solve_certificate, verify_interval_certificate
from model import NetworkConfig

net = NetworkConfig("Wheatstone bridge/network/model.json")
certificate = solve_certificate(net, rate=0.98)
if certificate is not None:
    report = verify_interval_certificate(net, certificate, rate=0.98)
    print(report)
```

The LMI uses the true raw second moments and the exact expected MPC cost in nominal flow coordinates. For a state direction a and plan derivative d, the half-gradient derivative is F a + K d. Each free source and stage has one nonnegative multiplier on its stationarity identity. A single positive definite matrix P bounds the expected next-state squared P-norm by the chosen rate times the current squared P-norm.

The search first tries a global CVXPY/Clarabel LMI for small blocks. Otherwise it adaptively partitions the active faces and uses SciPy to search for a common P with per-case multipliers. The search verifies coverage and checks the original inequalities. A false result for Assumption 3.2 means that the chosen search did not certify the specified contraction. Read the reason on standard error.

Both searches return one common metric, an integer mask for each case and the corresponding multipliers. The interval checker in `assumption_verification.py` uses python-flint (Arb) to independently rebuild the nominal-flow cost blocks and stochastic pullbacks from the JSON. It verifies complete coverage, positive definiteness, the metric bounds and a lower bound on every LMI slack. A floating-point Cholesky factor supplies a candidate. The checker proves strict diagonal dominance of the residual using intervals. The 160-bit precision applies to this check. Each command solves only once and stores no certificate. Both network requirements files include python-flint for this step.

The discrete state law uses decimal coefficients. The conditional state law also encloses rounding of each nonzero exported state coefficient, probability and residual support value with an absolute radius of 1e-14. Structural zeros stay zero. This covers repeated cutoffs with zero theoretical mass. Source covariances use the full linear transformation of the uniform draws. The rank test and nominal stability witness use the nominal JSON coefficients. A failed certificate search or interval proof is inconclusive about stability.

## Moment identification

Both networks use `make_estimator(net, mode)` from `proposed_moment_identification.py`. The method identifiers below are separate from the group labels in the paper and the saved figures.

| Method | Estimated moments | Conservation | Topology zeros and shared source demand | Solver | Paper group |
| --- | --- | --- | --- | --- | --- |
| (i) | Mean | Yes | Yes | ADMM | Mean-only MPC |
| (ii) | Joint | Yes | Yes | ADMM | (i) |
| (iii) | Joint | No | Yes | ADMM | (iii) |
| (iv) | Joint | Yes | No | Covariance factorization and adaptive subspace | (ii) |
| (v) | Joint | No | No | Covariance factorization and adaptive subspace | (iv) |

The joint training paths from method (ii) supply the baseline. Each ablation fits exactly (iii), (iv) and (v) using those same observations.

For (i)–(iii), pass a mode string such as `"iii"` or an `IdentificationMode` value. Call `observe(state, split, successor)` once per transition, then `fit()` at each desired budget. For a complete segment, call `observe_segment(states, splits)` with one more state than split. All five estimators take their coordinates and dimensions from the supplied `NetworkConfig`. They can be constructed directly from the shared directory. The two structured joint fits use the same regularized losses, nonnegative means and a positive semidefinite lift. Method (ii) imposes conservation on both moments via the null space of the lifted equalities. Method (iii) projects onto the full positive semidefinite cone in the same topology-restricted coordinates. Both check primal and dual residuals. With default settings, Wheatstone uses dense Cholesky and Yangtze uses sparse LU for the second-moment solve.

### Augmented coordinates and sparse statistics

Both networks use `normalized_observations` for (i)–(v). It restores both fractions of each two-outlet split when needed. Equation (29) uses the physical fractions multiplied by `observable_input_basis` in row-vector notation. The basis contains the normalized simplex center and the tangent directions of each source. The state, projected input and successor share the divisor `sqrt(1 + number of sources + ||x||²)`.

| Network | Physical fractions | Augmented input coordinates | First feature length | Second feature length before row selection |
| --- | ---: | ---: | ---: | ---: |
| Wheatstone bridge | 4 | 3 | 8 | 36 |
| Yangtze River Delta | 8 | 6 | 75 | 2,850 |

`SparseMomentStatistics` handles (i)–(iii) for online updates and trajectory replay. The first Gramian stores only diagonal entries and coefficient pairs that occur together in an output row. Each shared source demand receives one ridge term. Method (i) stops here.

For (ii) and (iii), the code combines coefficients of identical monomials before selecting the nonzero columns in each row's index set Jᵢ in (24). The symmetric features and responses use diagonal entries first and scale off-diagonals by √2. Each row starts with its own λI and zero data vector and updates only its selected features, as in (32). Rows of equal dimensions are processed together. At each fit, the row maps convert these regularized blocks to the raw moment variables of the ADMM solver. This applies the operator ridge exactly once.

Methods (iv) and (v) admit independent physical entries and pass normalized features and targets to the covariance subspace solver. Both compute the observable mean and covariance factors. They share the Gramian and right-hand side of each prefix. The conserving fit imposes C mu = 1 and C L = 0. The second fit drops both equalities. Projected gradients and Ritz residuals provide numerical diagnostics. One Ritz pair alone cannot certify a lower bound on the least eigenvalue.

### Evaluation

`MomentErrors(net, reference=None, joint=True)` in `moment_evaluation.py` uses the model's true moments by default. The full-split experiment passes the oracle fields from the paired design as its reference. MPC and Xing MALS both use `100 * norm(theta_hat - theta) / norm(theta)` with the Euclidean norm. The vector contains the entries of A on P followed by one mean per source, including a shared demand only once. The metric is recorded as `coefficient_l2` in new per-group summaries. Both second-moment errors measure the relative operator error. The compact MPC archive stores square raw moments. The full-split MPC and both Xing archives store the unscaled upper triangle. The latter uses a sparse operator Gram matrix for scoring.

`moment_evaluation.py` checks covariance factors and computes the same operator error for both networks. Wheatstone uses explicit raw moment matrices. Yangtze uses inner products of factors to avoid expanding the full matrix. In the two dense ablations, the observable mean metric agrees with the coefficient norm on structured fits and includes every estimable entry when the topology is unrestricted. The objective and regularization are unchanged. Only the conserving variant requires zero weighted column sums in the covariance directions.

### First-moment ADMM

Both Mean-only MPC and the first stage of Xing MALS call `ConservingMeanSolver.solve` in `proposed_moment_identification.py`. In both networks, `Controller.plan` and `Controller.plans` call `ActiveSetPolicy.solve` for the control QPs during training and testing. Each fitted objective has its own active-set cache.

Each caller supplies the ridge-regularized quadratic. Wheatstone converts its weighted column sums to ordinary unit sums after applying the ridge in physical coordinates. The ADMM quadratic update uses a Cholesky factorization or, for the QR-compressed Yangtze Xing design, an SVD of the augmented regression. The same ridge term appears once in each representation. The penalty parameter controls the ADMM iterations independently of the ridge weight.

The constraint update projects each conserved column onto its simplex and clips the other coordinates, including the source means, at zero. The solver returns this feasible iterate after checking the primal residual, the diagonally scaled dual residual and the change in the projected coefficients. The default absolute and relative tolerances are 1e-10 and 1e-9. A failure to converge within 30,000 iterations raises an error.

## Shared Xing estimator

Both modes read the same topology and conservation data. For a column j listed in `S_A`, the fitted mean satisfies `sum_i Y_A[i] * A_hat[i,j] = Z_A[j]`, with the right-hand side taken in the order of `S_A`. On the state coefficient support the normalized constraint matrix C satisfies `C @ mean_A = 1` and `C @ covariance_A = 0`. The first stage enforces the weighted sums with ADMM. The second projects the covariance onto the positive semidefinite cone in the nullspace of C. The three internal columns in Wheatstone have nonuniform weights. Yangtze uses the unit weights in its JSON. Every source has one nonnegative demand mean shared by its entry links.

The shared `input_schedule(net)` builds a 50-step input law. `generate_open_loop(system, initial, plant_seeds, input_seeds, steps)` takes one seed pair per path and the number of steps per path. The schedule draws independent Beta fractions for compact control inputs and source-wise Dirichlet fractions for full inputs. The optional `schedule=` argument accepts a previously saved design. The returned `OpenLoopData` contains the aligned states, applied splits, realized disturbances and scheduled input moments. The runner uses the same disturbances for the paired oracle.

The drivers pass one array of aligned state paths to `fit_xing_mals`. The first axis gives the number of trajectories, N. For a fixed initial condition, use independent draws under the same input schedule. At each time the estimator averages states and outer products across the paths. The input moments come from the scheduled input law.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `states` | `(N, T+1, n)` | One initial state and T successor states per path |
| `input_mean` | `(T, m)` | Scheduled input mean |
| `input_raw` | `(T, m, m)` | Scheduled raw second input moment |
| `budget` | Optional integer | Total number of transitions. Each path contributes the first `budget // N` steps. The budget must be divisible by N and defaults to N times T. |

For a Python call, start in the shared `Codes` directory and supply the trajectory arrays described above.

```python
from model import NetworkConfig
from xing_mals import fit_xing_mals, xing_solver

net = NetworkConfig("Wheatstone bridge/network/model.json")
solver = xing_solver(net)
fit = fit_xing_mals(states, input_mean, input_raw, ridge=net.ridge, solver=solver)
source_means = fit.demands
```

For a single fit, pass `net=net` in place of `solver=solver`. The default uses the common numerical mode.

For one path of shape `(T+1, n)`, pass `path[None, :, :]`. For ten paths, pass `np.stack(paths)`. Reuse the solver across prefixes of the same experiment.

| Network | n | m | N | T | Ridge | Source means |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wheatstone bridge | 5 | 3 | 1 | 5,000 | 0.001 | 2 |
| Yangtze River Delta | 69 | 8 | 10 | 2,000 | 0.0001 | 3 |

The first ridge penalty acts on all physical means. The second acts on the full raw moment operator before covariance projection. The returned raw moment retains the cross products of the means. The modes can follow different numerical iteration paths. Numerical equivalence between modes has not been tested.
