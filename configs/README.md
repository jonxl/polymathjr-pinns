# Experiment presets

The shared package is `PINNStudies` (`src/PINNStudies.jl`). Active training and
evaluation entry points import the same modules. Direct includes and the old
`power_series_variation` name remain available for legacy scripts and results.
New model metadata uses `power_series` plus `coefficient_weighting = "descending"`.

Available presets:

- `power_series_standard.toml`: power series with uniform coefficient supervision.
- `power_series_descending.toml`: the same representation with descending coefficient weights.
- `eigenvalue_standard.toml`: eigenvalue representation with solution-space supervision.

Each preset has independent model, objective, data, training, and run sections.
Model and data seeds are separate. A data count of zero selects the existing
experiment-specific count. Geometry comparisons use trace/determinant inputs for
both representations. Explicit command-line options override preset values.

Preview one preset without creating a run:

```bash
julia --project=. scripts/generalization_variants.jl \
  --config configs/power_series_descending.toml --dry-run
```

Run one preset and export its report:

```bash
julia --project=. -t auto scripts/generalization_variants.jl \
  --config configs/power_series_descending.toml --report
```

Compare all three variants with 10,000 iterations per model:

```bash
nohup bash scripts/shared/run_generalization_study.sh > launch.log 2>&1 < /dev/null &
```

Change the generalization study budget with `STUDY_ITERATIONS` (use a positive integer):

```bash
STUDY_ITERATIONS=19000 nohup bash scripts/shared/run_generalization_study.sh > launch.log 2>&1 < /dev/null &
STUDY_ITERATIONS=1000000 nohup bash scripts/shared/run_generalization_study.sh > launch.log 2>&1 < /dev/null &
```

Run a degree sweep with `STUDY_DEGREES`:

```bash
STUDY_DEGREES=20,25,30,35 nohup bash scripts/shared/run_generalization_study.sh > launch.log 2>&1 < /dev/null &
```

Every experiment is trained for both power-series weightings at each degree. Results for
degree N are saved under `jobs/degree-N/`. One degree (`STUDY_DEGREES=35`) is the ordinary
study at that degree, with the usual flat `jobs/` layout.

**Filling the GPU.** Jobs start while measured GPU and host memory have room for one
more (`utils/resources.jl`): the room one job needs is learned from the jobs already
running, and a reserve (the larger of 1 GiB and 10 % of GPU memory, and of 2 GiB and 10 %
of host memory) is always left free. A job that still runs out of GPU memory is cleared
and retried when there is room.

Each experiment asks for all of its networks at once, and networks that arrive together
and share a representation, layer widths, inputs, collocation grid, degree and iteration
count form one *stack*, trained in a single batched forward and backward pass
(`utils/training_broker.jl`, `architectures/stacked_training.jl`). Each network keeps its
own seed, data, coefficient weighting and loss weights and trains exactly as it would
alone, up to floating-point rounding; `stack.json` in its folder records which networks
shared its pass. A stack that does not fit on the GPU is halved and retried, and a network
that diverges fails alone. Uniform and descending power series share stacks; eigenvalue
networks form their own, so all three variants train at the same time. The staged runner
(`scripts/staged_variants.jl`) works the same way.

- `STUDY_MAX_BATCH` caps networks per stack (default 0, no cap); `1` trains each network
  alone, one job at a time, as before.
- `STUDY_LANES` caps jobs running at once (default 0: as memory allows).

Compare stack limits on a new machine:

```bash
julia --project=. -t auto scripts/shared/throughput_benchmark.jl --max-batch 1,8,32,0
```

Measure how many networks one GPU pass can train (training only):

```bash
julia --project=. scripts/shared/stack_capacity.jl --sizes 1,16,64,128,256
```

The eigenvalue model has no series degree, so a sweep trains it once and compares every
degree against that one model.

Every variant optimises three terms: `pde * PDE + ic_weight * IC + supervised_weight * supervision`.
For the power series the PDE multiplier is `pde_weight * (N + 1)`; for the eigenvalue model it
is `pde_weight` alone. Set `ic_weight = 0` in a preset to reproduce runs made before the
initial-condition term joined the objective.

The report names the degree on every power-series column, and the
command center gains a power-series degree selector. The Julia flags are `--degrees`, `--max-batch` and `--lanes`.

`scripts/staged_variants.jl` is a separate, smaller run: one model per variant on a shared
dataset, without the generalization experiments.

To use a preset through Bash, set `STUDY_CONFIG`. Budget precedence is: explicit
third positional argument, `STUDY_ITERATIONS`, preset budget, then the 10,000
default. Presets retain their own configured budgets.
`--variants power_series_standard,power_series_descending,eigenvalue_standard`
selects comparison variants; the old `--reps` flag and names are accepted too.

Each new run gets `results/YYYY-MM-DD/run-TIME-ID/` containing:

- `config.toml`: resolved settings, including each experiment job's defaults.
- `manifest.json`: source hashes, job status/errors, and report status.
- `source/`: a snapshot of the code and dependency manifests used for the run.
- `run.log`: warnings, errors, and concise status messages, without terminal redraws.
- `jobs/`: model checkpoints, per-model configurations, status, and loss histories.
- `report/`: HTML and exported figures when `--report` is requested.

`launch.log` prints the run location. An explicit `--output-root` must be empty.
The portable CUDA study also uses date/run directories by default; an explicit
`DUAL_STUDY_ROOT` retains its existing immutable-bundle validation and completed-model reuse.
It keeps its existing seed-specific subdirectory inside the run directory.

The optimizer remains Adam with the existing learning rate and objective:
`pde_weight * num_supervised * PDE + supervised_weight * supervision`.
Initial-condition loss is diagnostic. Changing N also changes `num_supervised`,
so objective magnitudes across N are not directly comparable. New CSVs store
weighted contributions; new plots separate those from raw diagnostics. Old
histories are displayed without inventing missing weights.

Solution accuracy is evaluated against the analytic solution. Power-series
reports additionally record true-coefficient truncation error at the same
points. These are different errors, not additive quantities; larger N does not
guarantee better learned accuracy. Degree sweeps require coefficient targets
through the largest requested N. Saved approximation summaries identify their
evaluation domain (currently training equations); held-out comparisons remain
in the experiment's evaluation panels.

Interrupted training returns an explicit status and is not saved as a completed
model. Independent failed jobs are recorded while other jobs finish; the launcher
then exits unsuccessfully. A hard system kill cannot update status, so a manifest
left at `running` is not proof that a process is alive. Model checkpoints support
weight restoration; exact optimizer/RNG-state resume is not introduced here.

This refactor does not resolve the previous full-study out-of-memory failure.
