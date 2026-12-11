# =============================================================================
# utils/variants.jl — Variant registry + per-GPU dispatch
#
# A variant is a leaf in a tree:
#
#     representation (:power_series | :eigenvalue)   ← root, fixes loss form
#       neuron_count, N, maxiters, seed_offset      ← free parameters
#
# The variant name (e.g. "ps_N20", "eig") is the durable identifier that
# goes into checkpoint metadata and output directory names.
#
# `build_jobs(specs, dataset, ...)` resolves a list of VariantSpecs into
# VariantJobs with a round-robin device assignment. `run_staged_variants`
# spawns one worker task per job, binds CUDA.device! per the assignment, and
# drives a single TUI.GPUBoard so all devices are visible simultaneously.
#
# Each worker task calls CUDA.device!(i) FIRST, before touching any other CUDA
# state — see plans/active/staged-gpu-runs.md II.1 (task-local device + the
# default-device hazard). On CPU-only boxes CUDA.functional() is false; the
# device_names() fallback returns a single "CPU" slot and workers stay
# sequential (one CPU "GPU" row, jobs dispatched in order).
# =============================================================================

module Variants

if isdefined(parentmodule(@__MODULE__), :PINN)
  import ..PINN
else
  include("../architectures/PINN.jl")
end
using .PINN

if isdefined(parentmodule(@__MODULE__), :TUI)
  import ..TUI
else
  include("../utils/tui.jl")
end
using .TUI

if isdefined(parentmodule(@__MODULE__), :helper_funcs)
  import ..helper_funcs
else
  include("../utils/helper_funcs.jl")
end
using .helper_funcs

if isdefined(parentmodule(@__MODULE__), :Plugboard)
  import ..Plugboard
else
  include("../utils/plugboard.jl")
end
using .Plugboard

if isdefined(parentmodule(@__MODULE__), :RunManagement)
  import ..RunManagement
else
  include("run_management.jl")
end
if isdefined(parentmodule(@__MODULE__), :TrainingBroker)
  import ..TrainingBroker
else
  include("training_broker.jl")
end
using CUDA
using JSON
using Dates
using Random

export VariantSpec, VariantJob,
       build_jobs, run_staged_variants,
       device_names, generate_shared_dataset, write_manifest,
       staged_specs, required_terms

# ---------------------------------------------------------------------------
# VariantSpec — declarative leaf of the variant tree
# ---------------------------------------------------------------------------

"""
    VariantSpec(name, representation; N=20, neuron_count=64, maxiters=3000, seed_offset=0)

One variant to train. `name` is the durable identifier (used for the output
directory and as the variant slot label in the GPUBoard). `representation`
fixes the encode/loss/reconstruct triple — see plans/active/staged-gpu-runs.md
III.1 — so all four inseparable operations move together.
"""
struct VariantSpec
  name::String
  representation::Symbol
  N::Int
  neuron_count::Int
  maxiters::Int
  seed_offset::Int
  model::PINN.ModelConfig
  loss::PINN.LossConfig
end

function VariantSpec(name::AbstractString, representation::Symbol;
                     N::Int=20, neuron_count::Int=64, maxiters::Int=3000,
                     seed_offset::Int=0, model=PINN.ModelConfig(hidden_widths=fill(neuron_count,3)),
                     loss=PINN.LossConfig(coefficient_weighting=PINN.coefficient_weighting(representation)))
  representation in (:power_series, :eigenvalue, :power_series_variation) || error(
    "VariantSpec: representation must be :power_series, :eigenvalue or :power_series_variation, got :$representation")
  return VariantSpec(String(name), PINN.canonical_representation(representation), N, neuron_count, maxiters, seed_offset,model,loss)
end

# ---------------------------------------------------------------------------
# Staged grid — which variants one staged run trains
# ---------------------------------------------------------------------------

# The loss evaluates 1/n! from a fixed table, so the degree cannot exceed it.
const MAX_DEGREE = length(PINN.loss_functions.INV_FACT) - 1

"""
    staged_specs(; representations, degrees, weightings, neuron_count, maxiters) → Vector{VariantSpec}

The staged grid. Power series contributes one variant per (degree, weighting)
pair; eigenvalue contributes exactly one, because its network does not depend
on the degree and it has no coefficient weighting.

Both weightings of one degree share a seed, so they differ only in the loss.
Uniform variants keep the existing `ps_N<degree>` name; others are
`ps_<weighting>_N<degree>`.
"""
function staged_specs(; representations=(:power_series, :eigenvalue),
                      degrees=(20, 25, 30, 35),
                      weightings=(:uniform, :descending),
                      neuron_count::Int=64, maxiters::Int=3000)
  specs = VariantSpec[]
  if :power_series in representations
    isempty(degrees) && error("staged_specs: power series needs at least one degree")
    isempty(weightings) && error("staged_specs: power series needs at least one weighting")
    allunique(degrees) || error("staged_specs: degrees must be distinct, got $(collect(degrees))")
    allunique(weightings) || error("staged_specs: weightings must be distinct, got $(collect(weightings))")
    for N in degrees
      1 <= N <= MAX_DEGREE || error("staged_specs: degree must be in 1:$MAX_DEGREE, got $N")
      for weighting in weightings
        name = weighting === :uniform ? string("ps_N", N) : string("ps_", weighting, "_N", N)
        push!(specs, VariantSpec(name, :power_series;
          N=N, neuron_count=neuron_count, maxiters=maxiters, seed_offset=N,
          loss=PINN.LossConfig(coefficient_weighting=weighting)))
      end
    end
  end
  if :eigenvalue in representations
    push!(specs, VariantSpec("eig", :eigenvalue;
      N=20, neuron_count=neuron_count, maxiters=maxiters, seed_offset=9999))
  end
  isempty(specs) && error("staged_specs: no variants selected from $(collect(representations))")
  return specs
end

"""
    required_terms(specs) → Int

The `num_terms` to generate the shared dataset with: the largest degree in the
grid. Each ODE then carries every coefficient any variant supervises, and a
lower-degree variant reads a prefix of the same row.
"""
required_terms(specs) = maximum(s.N for s in specs)

# ---------------------------------------------------------------------------
# VariantJob — resolved, ready-to-run
# ---------------------------------------------------------------------------

"""
    VariantJob

Resolved variant: `spec` + a `device_id` (1-indexed, into the visible device
space returned by `device_names()`) + an `output_dir` + a shared `dataset`.
The dataset is held by reference — all variants train on the SAME ODE pool.
"""
struct VariantJob
  tag::String
  spec::VariantSpec
  device_id::Int
  output_dir::String
  dataset::Dict
end

# ---------------------------------------------------------------------------
# Device enumeration
# ---------------------------------------------------------------------------

"""
    device_names() → Vector{String}

Human-readable device names, one per visible CUDA device
(`CUDA_VISIBLE_DEVICES` renumbers physical → visible; we use the visible
space, which is what CUDA.device! accepts). Falls back to ["CPU"] when no
CUDA is present.
"""
function device_names()
  if !CUDA.functional()
    return String["CPU"]
  end
  n = CUDA.ndevices()
  return [string("GPU ", i, " (", CUDA.name(CUDA.CuDevice(i)), ")") for i in 0:(n - 1)]
end

# ---------------------------------------------------------------------------
# Shared dataset generation
# ---------------------------------------------------------------------------

"""
    generate_shared_dataset(; n_per_region::Int=200, num_terms::Int=21,
                            regions=TRACE_DET_REGIONS, seed::Int=1234) → Dict

Generate a single fixed, seeded ODE dataset, shared by every variant in a
run. Sampling across `regions` (default: all six trace-determinant regions)
gives a balanced pool; `num_terms+1` matches the supervised target length.

Deterministic given `seed`: same seed → same dataset, so runs are
reproducible and a re-run can pick up where it left off.
"""
function generate_shared_dataset(; n_per_region::Int=200, num_terms::Int=21,
                                 regions=Plugboard.TRACE_DET_REGIONS,
                                 seed::Int=1234)
  rng = MersenneTwister(seed)
  return Plugboard.generate_region_dataset(regions, n_per_region, num_terms;
                                          a0=1.0f0, a1=0.0f0,
                                          tau_lim=2.0f0, delta_lim=2.0f0,
                                          rng=rng)
end

# ---------------------------------------------------------------------------
# Job-list builder (round-robin device assignment)
# ---------------------------------------------------------------------------

"""
    build_jobs(specs, dataset, output_root; n_devices=0) → Vector{VariantJob}

Resolve a list of `VariantSpec`s into `VariantJob`s with round-robin device
assignment over the visible CUDA devices (or one CPU slot when no GPU).

Round-robin gives a stable assignment (the same spec list always lands on
the same slots) and matches the "one model per GPU" pattern (Q2 in the
staged-gpu-runs plan). When jobs outnumber devices, later jobs queue on
the same devices — the GPUBoard then shows the LAST-loaded variant on each
device, which is what users expect from the cashier-board metaphor.
"""
function build_jobs(specs::AbstractVector{VariantSpec}, dataset::Dict,
                    output_root::AbstractString;
                    n_devices::Int=0)
  if n_devices <= 0
    n_devices = length(device_names())
  end
  # Missing targets would be zero-padded and still supervised, silently
  # training the high-order coefficients toward zero. Refuse instead.
  available = minimum(length, values(dataset); init=typemax(Int))
  for spec in specs
    spec.representation === :power_series || continue
    spec.N + 1 <= available || error(
      "build_jobs: variant $(spec.name) supervises $(spec.N + 1) coefficients but the dataset " *
      "carries only $available per ODE; generate it with num_terms=$(required_terms(specs))")
  end
  jobs = VariantJob[]
  for (i, spec) in enumerate(specs)
    dev = ((i - 1) % n_devices) + 1      # 1-indexed into device_names()
    dir = joinpath(output_root, "staged-", spec.name)
    push!(jobs, VariantJob(spec.name, spec, dev, dir, dataset))
  end
  return jobs
end

# ---------------------------------------------------------------------------
# run_staged_variants — per-GPU dispatch + GPUBoard render
# ---------------------------------------------------------------------------

"""
    run_staged_variants(jobs; benchmark_dataset=nothing, run=nothing, lanes=1, max_batch=1)

Train every job's variant and save it to `job.output_dir/model.checkpoint`. Every
job binds `CUDA.device!(job.device_id - 1)` as its first CUDA action (per
staged-gpu-runs.md II.1 rule 1; on CPU-only boxes the binding is a no-op).

`lanes` caps jobs running at once on each device; `lanes = 0` admits them while
measured GPU and host memory have room (see `Resources.MemoryGate`), retrying a
job that runs out of GPU memory. `max_batch` other than 1 stacks the networks of
concurrently running jobs through a training broker (0: no limit per stack).
The board shows one row per device: jobs running, jobs finished, latest job.
"""
function run_staged_variants(jobs::AbstractVector{VariantJob};
                             benchmark_dataset::Union{Dict,Nothing}=nothing, run=nothing,
                             lanes::Int=1, max_batch::Int=1)
  lanes >= 0 || error("run_staged_variants: lanes must be nonnegative, got $lanes")
  max_batch >= 0 || error("run_staged_variants: max_batch must be nonnegative, got $max_batch")
  devs = device_names()
  gate = lanes == 0 ? RunManagement.Resources.MemoryGate() : RunManagement.Resources.LaneGate(length(devs), lanes)
  board = TUI.JobBoard(devs, [count(j -> j.device_id == d, jobs) for d in eachindex(devs)])
  run_all() = RunManagement.run_jobs(jobs; run=run, gate=gate,
                                     reset=job -> rm(job.output_dir; recursive=true, force=true)) do job
    CUDA.functional() && CUDA.device!(job.device_id-1)
    TUI.job_started!(board, job.device_id, job.tag)
    try
      _run_one_job!(job)
    finally
      TUI.job_finished!(board, job.device_id, job.tag)
    end
  end
  return max_batch == 1 ? run_all() : TrainingBroker.with_training_broker(run_all; max_batch)
end

# Worker body — kept private; called inside a task spawned by run_staged_variants.
function _run_one_job!(job::VariantJob)
  mkpath(job.output_dir)
  settings = _build_settings(job)
  result = TrainingBroker.train(settings, job.output_dir; run_id=job.tag)
  result.status === :completed || throw(InterruptException())
  # Representations come through metadata so the checkpoint loader can reconstruct u(x) for either.
  PINN.SafeTensorSnapshots.save_checkpoint(
    joinpath(job.output_dir, "model.checkpoint"),
    result.parameters, result.model, settings.seed;
    representation=settings.representation,
    extra_metadata=Dict{String,Any}(
      "objective_components" => "pde + bc + supervised",
      "diagnostic_components" => "",
      "variant_name" => job.tag,
      "coefficient_weighting" => String(settings.loss.coefficient_weighting),
    )
  )
  return result
end

function _build_settings(job::VariantJob)
  xs = collect(range(Float32(0.0), Float32(1.0), length=22))
  return PINNSettings(
    job.spec.neuron_count,
    1234 + job.spec.seed_offset,
    Dict{Any,Any}(job.dataset),
    job.spec.maxiters,
    job.spec.N,
    job.spec.N + 1,
    22,                                 # num_points (≥ N+1)
    Float32(0.0), Float32(1.0),
    Float32(1.0), Float32(1.0),         # supervised / pde weights
    xs, "adam", job.spec.representation, :coefficients; model=job.spec.model,loss=job.spec.loss,
  )
end

# ---------------------------------------------------------------------------
# Manifest writer
# ---------------------------------------------------------------------------

"""
    write_manifest(path, jobs, dataset_meta; n_devices)

Persist a run manifest: job list, device assignments, dataset metadata.
Lets a future restart decide which jobs are done / running / fresh.
"""
function write_manifest(path::AbstractString, jobs::AbstractVector{VariantJob},
                        dataset_meta::Dict; n_devices::Int=length(device_names()))
  entries = [
    Dict(
      "tag" => j.tag,
      "representation" => String(j.spec.representation),
      "coefficient_weighting" => String(j.spec.loss.coefficient_weighting),
      "hidden_widths" => j.spec.model.hidden_widths,
      "activation" => String(j.spec.model.activation),
      "N" => j.spec.N,
      "neuron_count" => j.spec.neuron_count,
      "maxiters" => j.spec.maxiters,
      "seed_offset" => j.spec.seed_offset,
      "device_id" => j.device_id,
      "output_dir" => j.output_dir,
    ) for j in jobs
  ]
  payload = Dict(
    "created_at" => Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"),
    "n_devices" => n_devices,
    "device_names" => device_names(),
    "dataset" => dataset_meta,
    "jobs" => entries,
  )
  open(path, "w") do io
    JSON.print(io, payload, 2)
  end
  return path
end

end # module Variants