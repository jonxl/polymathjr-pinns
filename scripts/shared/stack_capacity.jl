# =============================================================================
# scripts/shared/stack_capacity.jl — how many networks one GPU pass can train.
#
# Times the stacked trainer alone (no data generation, evaluation or saving) for
# several stack sizes on realistic problems, and reports milliseconds per Adam
# iteration, network-iterations per second, and the speed-up over one network.
#
#     julia --project=. scripts/shared/stack_capacity.jl
#     julia --project=. scripts/shared/stack_capacity.jl --sizes 1,8,64,256 --equations 200 --iterations 300
# =============================================================================

using ArgParse, Printf, Random, CUDA
using PINNStudies
const P = PINNStudies.PINN
const E = PINNStudies.Experiments
const Plugboard = PINNStudies.Plugboard

s = ArgParseSettings(description="Time stacked training for several stack sizes")
@add_arg_table! s begin
  "--sizes";      arg_type = String; default = "1,4,16,64,128"; help = "Comma-separated stack sizes"
  "--equations";  arg_type = Int;    default = 200;  help = "Training equations per network"
  "--iterations"; arg_type = Int;    default = 300;  help = "Adam iterations per timed run"
  "--degree";     arg_type = Int;    default = 20;   help = "Power-series degree N"
end
args = parse_args(s)
sizes = [parse(Int, strip(t)) for t in split(args["sizes"], ",") if !isempty(strip(t))]

data(seed) = Plugboard.generate_region_dataset(Plugboard.TRACE_DET_REGIONS, cld(args["equations"], 6), args["degree"];
    a0=1f0, a1=0f0, tau_lim=2f0, delta_lim=2f0, rng=MersenneTwister(seed))
function members(representation, M, iterations)
  [E.settings_for(E.ExperimentConfig(representation=representation, N=args["degree"], maxiters=iterations,
      input_encoding=:trace_determinant,
      loss=P.LossConfig(coefficient_weighting=isodd(m) ? :uniform : (representation === :eigenvalue ? :uniform : :descending))),
      data(m); seed_offset=m, input_encoding=:trace_determinant) for m in 1:M]
end

function run(representation, M, iterations)
  mktempdir() do dir
    CUDA.functional() && CUDA.reclaim()
    settings = members(representation, M, iterations)
    seconds = @elapsed P.train_stacked(settings, [joinpath(dir, "n$m") for m in 1:M]; run_ids=["n$m" for m in 1:M], metrics_interval=iterations)
    return seconds
  end
end

println("Device: ", CUDA.functional() ? CUDA.name(CUDA.device()) : "CPU", "; ", args["equations"], " equations per network; ",
        args["iterations"], " iterations per run")
function table(representation)
  run(representation, 2, 3)   # compile
  base = nothing
  println("\n", representation, "\n stack  ms/iteration  network-iterations/s  throughput vs one network")
  for M in sizes
    # Time two lengths and take the difference, so set-up (buffers, initial weights) is excluded.
    long, short = run(representation, M, args["iterations"]), run(representation, M, 10)
    per_iteration = (long - short) / (args["iterations"] - 10)
    rate = M / per_iteration
    base = something(base, rate)
    @printf(" %5d  %12.2f  %20.0f  %24.1fx\n", M, 1000per_iteration, rate, rate / base)
  end
end
foreach(table, (:power_series, :eigenvalue))
