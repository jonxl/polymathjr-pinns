# =============================================================================
# scripts/shared/throughput_benchmark.jl — how many networks to stack per GPU pass.
#
# Runs one fixed set of real generalization jobs (every listed experiment for all
# three variants) once per stack limit, in a single Julia process, and reports for
# each: wall time, speed-up over the first limit, networks trained per minute, peak
# GPU memory, mean GPU utilisation and peak host memory.
#
# A limit of 1 is the unstacked baseline: one job at a time, each network alone.
# Any other limit admits jobs as memory allows and trains through the broker, which stacks
# the networks they request together (0: no limit).
#
# Usage, on the training machine:
#     julia --project=. -t auto scripts/shared/throughput_benchmark.jl
#     julia --project=. -t auto scripts/shared/throughput_benchmark.jl --max-batch 1,4,16,0 --maxiters 500
#
# A warm-up pass compiles every training and evaluation path first. Each pass trains
# the same jobs with the same seeds, so wall times are directly comparable.
# Evaluation is a fixed cost per job: with few iterations it takes a larger share of
# each pass than it will in a full-length run.
#
# Results go to <output-root>/throughput_benchmark.csv and the console.
# =============================================================================

using ArgParse, Dates, Printf, Logging
using PINNStudies
using PINNStudies: GeneralizationVariants, ExperimentConfiguration
using .GeneralizationVariants
const GG = GeneralizationVariants.GeometryExperiments.GeneralizationGeometry
const CUDA = GeneralizationVariants.CUDA

function parse_commandline()
  s = ArgParseSettings(description="Measure training throughput at several stack limits")
  @add_arg_table! s begin
    "--max-batch"
      help = "Comma-separated stack limits to compare (1: no stacking; 0: no limit)"
      arg_type = String
      default = "1,8,32,0"
    "--experiments"
      help = "Comma-separated experiments, or all"
      arg_type = String
      default = "transfer,extrapolate,showcase,gen_radius,family_disks,parabola_slide"
    "--maxiters"
      help = "Adam iterations per network in each measured pass"
      arg_type = Int
      default = 300
    "--degree"
      help = "Power-series degree N"
      arg_type = Int
      default = 20
    "--output-root"
      help = "Empty folder for the benchmark's runs and results"
      arg_type = String
      default = joinpath("results", "throughput-benchmark-" * Dates.format(now(), "yyyy-mm-ddTHH-MM-SS"))
  end
  return parse_args(s)
end

parsed = parse_commandline()
limits = [parse(Int, strip(t)) for t in split(parsed["max-batch"], ",") if !isempty(strip(t))]
!isempty(limits) && all(>=(0), limits) && allunique(limits) || error("--max-batch must be distinct nonnegative integers")
label(limit) = limit == 1 ? "alone" : limit == 0 ? "no limit" : string(limit)
experiments = parsed["experiments"] == "all" ? collect(GeneralizationVariants.ALL_EXPERIMENTS) :
  [Symbol(strip(t)) for t in split(parsed["experiments"], ",") if !isempty(strip(t))]
root = parsed["output-root"]
ispath(root) && !isempty(readdir(root)) && error("Output root is not empty: $root")
mkpath(root)

# The same jobs the launcher builds for these experiments, variants and degree.
base = ExperimentConfiguration.load_config(nothing)
function specs_for(maxiters)
  base["training"]["maxiters"] = maxiters
  [GeneralizationSpec(exp, variant;
      Ng = exp in GeneralizationVariants.GEOMETRY_EXPERIMENTS ? GG.jeet_controls(exp).ng : 31,
      maxiters = maxiters,
      config = GeneralizationVariants.job_config(base, variant, exp, parsed["degree"]))
   for variant in (:power_series, :power_series_variation, :eigenvalue) for exp in experiments]
end

# ---- resource sampling ------------------------------------------------------
gpu_present = CUDA.functional() && Sys.which("nvidia-smi") !== nothing
"(memory used MiB, utilisation %) summed and averaged over the GPUs nvidia-smi lists."
function gpu_sample()
  gpu_present || return (NaN, NaN)
  try
    rows = split(strip(read(`nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits`, String)), '\n')
    values = [parse.(Float64, split(r, ',')) for r in rows]
    return (sum(v[1] for v in values), sum(v[2] for v in values) / length(values))
  catch
    return (NaN, NaN)
  end
end
function host_rss_gib()
  for line in eachline("/proc/self/status")
    startswith(line, "VmRSS:") && return parse(Int, split(line)[2]) / 2^20
  end
  return NaN
end

"Run `jobs` under one stack limit, sampling resources every second; returns the measurements."
function measure(jobs, limit, folder)
  lanes = limit == 1 ? 1 : 0   # stacked passes admit jobs as memory allows, like real runs
  stop = Threads.Atomic{Bool}(false)
  samples = Tuple{Float64,Float64,Float64}[]
  sampler = Threads.@spawn while !stop[]
    push!(samples, (gpu_sample()..., host_rss_gib()))
    sleep(1)
  end
  failed = false
  started = time()
  open(joinpath(folder, "benchmark.log"), "w") do io
    redirect_stdout(io) do
      with_logger(ConsoleLogger(io, Logging.Info)) do
        try
          run_generalization_variants(jobs; lanes = lanes, max_batch = limit)
        catch e
          failed = true
          @error "Pass failed" limit exception = (e, catch_backtrace())
        end
      end
    end
  end
  seconds = time() - started
  stop[] = true
  wait(sampler)
  networks = count(name -> name == "model.checkpoint", (f for (_, _, fs) in walkdir(folder) for f in fs))
  column(i) = filter(!isnan, getindex.(samples, i))
  peak(i) = isempty(column(i)) ? NaN : maximum(column(i))
  mean(i) = isempty(column(i)) ? NaN : sum(column(i)) / length(column(i))
  return (limit = limit, seconds = seconds, networks = networks, failed = failed,
          gpu_mib = peak(1), gpu_util = mean(2), host_gib = peak(3))
end

# ---- warm-up, then one measured pass per lane count -------------------------
measured_jobs(folder, maxiters) = build_gen_jobs(specs_for(maxiters), folder; n_devices = 1)
withenv("JULIA_TUI_OFF" => "1", "CI" => "1") do
  println("Jobs per pass: ", length(experiments) * 3, " (", join(experiments, ", "), " × 3 variants); ",
          parsed["maxiters"], " iterations; Julia threads: ", Threads.nthreads(),
          "; GPU sampling: ", gpu_present ? "nvidia-smi" : "unavailable")
  warm = joinpath(root, "warm-up"); mkpath(warm)
  for limit in unique([1; filter(!=(1), limits)[1:min(end, 1)]])   # compile the solo and stacked paths
    w = measure(measured_jobs(joinpath(warm, label(limit)), 2), limit, mkpath(joinpath(warm, label(limit))))
    @printf("Warm-up (%s) took %.0f s\n", label(limit), w.seconds)
  end
  global results = map(limits) do limit
    folder = joinpath(root, "max-batch-$(label(limit))"); mkpath(folder)
    r = measure(measured_jobs(folder, parsed["maxiters"]), limit, folder)
    @printf("stack limit %-8s: %7.1f s, %d networks%s\n", label(limit), r.seconds, r.networks, r.failed ? " (FAILED — see benchmark.log)" : "")
    r
  end
end

# ---- report ------------------------------------------------------------------
reference = first(results).seconds
open(joinpath(root, "throughput_benchmark.csv"), "w") do io
  println(io, "max_batch,seconds,speedup,networks,networks_per_minute,peak_gpu_mib,mean_gpu_util_percent,peak_host_gib,failed")
  for r in results
    @printf(io, "%d,%.2f,%.3f,%d,%.2f,%.0f,%.1f,%.2f,%s\n", r.limit, r.seconds, reference / r.seconds,
            r.networks, 60r.networks / r.seconds, r.gpu_mib, r.gpu_util, r.host_gib, r.failed)
  end
end
println("\n stack limit  seconds  speed-up  networks/min  peak GPU MiB  mean GPU %  peak host GiB")
for r in results
  @printf(" %-11s  %7.1f  %7.2fx  %12.1f  %12.0f  %10.1f  %13.2f%s\n", label(r.limit), r.seconds, reference / r.seconds,
          60r.networks / r.seconds, r.gpu_mib, r.gpu_util, r.host_gib, r.failed ? "  FAILED" : "")
end
ok = filter(r -> !r.failed, results)
if !isempty(ok)
  fastest = ok[argmin([r.seconds for r in ok])]
  println("\nFastest: stack limit $(label(fastest.limit)). Use STUDY_MAX_BATCH=$(fastest.limit) (or --max-batch $(fastest.limit)).")
end
println("Results: ", joinpath(root, "throughput_benchmark.csv"))
