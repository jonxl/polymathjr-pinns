# =============================================================================
# utils/resources.jl — admit work while the machine has room for it.
#
# `MemoryGate` decides how many jobs run at once from measured memory, not a fixed
# count: a job starts only while free GPU and host memory, minus a reserve, cover
# what one more job is expected to use. That expectation is learned from the jobs
# already running (their memory divided by their number, never decreasing), and a
# job that still runs out of GPU memory raises it before the job is retried.
#
# Any gate implements: acquire!(gate, job), release!(gate, job), retry!(gate, job, error).
# =============================================================================

module Resources

using CUDA

export MemoryGate, LaneGate, acquire!, release!, retry!, out_of_memory, memory_snapshot

const GiB = 2.0^30

"Whether an error, possibly wrapped by tasks, is the GPU running out of memory."
out_of_memory(e) = e isa CUDA.OutOfGPUMemoryError ||
  (e isa TaskFailedException && out_of_memory(e.task.exception)) ||
  (e isa CompositeException && any(out_of_memory, e.exceptions))

"""
    memory_snapshot() → (gpu_free, gpu_total, host_free, host_total) in bytes

GPU memory held in CUDA.jl's pool but not in use counts as free: new work can
reuse it. Without a usable GPU the GPU figures are zero.
"""
function memory_snapshot()
  gpu_free = gpu_total = 0.0
  if CUDA.functional()
    m = CUDA.MemoryInfo()
    gpu_free = Float64(m.free_bytes + m.pool_reserved_bytes - m.pool_used_bytes)
    gpu_total = Float64(m.total_bytes)
  end
  host = Dict{String,Float64}()
  for line in eachline("/proc/meminfo")
    name, value = split(line, ':')
    name in ("MemAvailable", "MemTotal") && (host[name] = parse(Float64, split(value)[1]) * 1024)
  end
  return (gpu_free = gpu_free, gpu_total = gpu_total,
          host_free = get(host, "MemAvailable", 0.0), host_total = get(host, "MemTotal", 0.0))
end

"""
    LaneGate(devices, lanes)

A fixed number of jobs at once on each device (`job.device_id`); never retries.
"""
struct LaneGate
  slots::Vector{Base.Semaphore}
end
LaneGate(devices::Integer, lanes::Integer) = (lanes >= 1 || error("lanes must be at least 1, got $lanes");
                                              LaneGate([Base.Semaphore(lanes) for _ in 1:devices]))
acquire!(gate::LaneGate, job) = Base.acquire(gate.slots[job.device_id])
release!(gate::LaneGate, job) = Base.release(gate.slots[job.device_id])
retry!(::LaneGate, job, e) = false

mutable struct MemoryGate
  lock::ReentrantLock
  running::Int
  limit::Int                   # most jobs at once; 0 for no cap
  need_gpu::Float64            # bytes one more job is expected to take
  need_host::Float64
  reserve_gpu::Float64         # always left free
  reserve_host::Float64
  base_gpu::Float64            # memory in use before any job started
  base_host::Float64
  poll::Float64                # seconds between admission checks
  last_admit::Float64
end

"""
    MemoryGate(; limit=0, need_gpu=512 MiB, need_host=1 GiB, poll=1.0)

`need_gpu`/`need_host` are the starting estimates of one job's memory; they only
grow as running jobs are measured. At most one job is admitted per `poll` seconds,
so each new job is seen using memory before the next is judged. The reserve is
the larger of 1 GiB and 10 % of GPU memory, and of 2 GiB and 10 % of host memory.
"""
function MemoryGate(; limit::Integer=0, need_gpu::Real=0.5GiB, need_host::Real=1GiB, poll::Real=1.0)
  limit >= 0 || error("limit must be nonnegative")
  s = memory_snapshot()
  return MemoryGate(ReentrantLock(), 0, limit, need_gpu, need_host,
                    max(1GiB, 0.1s.gpu_total), max(2GiB, 0.1s.host_total),
                    s.gpu_total - s.gpu_free, s.host_total - s.host_free, poll, 0.0)
end

# Raise the per-job estimates to what the running jobs are using on average.
function learn!(gate::MemoryGate, s)
  gate.running == 0 && return
  gate.need_gpu = max(gate.need_gpu, (s.gpu_total - s.gpu_free - gate.base_gpu) / gate.running)
  gate.need_host = max(gate.need_host, (s.host_total - s.host_free - gate.base_host) / gate.running)
end

function fits(gate::MemoryGate, s)
  gate.limit > 0 && gate.running >= gate.limit && return false
  gpu_ok = s.gpu_total == 0 || s.gpu_free - gate.reserve_gpu >= gate.need_gpu
  return gpu_ok && s.host_free - gate.reserve_host >= gate.need_host
end

"Wait until another job fits, then count it as running. A job always starts when none is running."
function acquire!(gate::MemoryGate, job=nothing)
  while true
    admitted = lock(gate.lock) do
      s = memory_snapshot()
      learn!(gate, s)
      ready = gate.running == 0 || (time() - gate.last_admit >= gate.poll && fits(gate, s))
      ready && (gate.running += 1; gate.last_admit = time())
      ready
    end
    admitted && return
    sleep(gate.poll / 4)
  end
end

function release!(gate::MemoryGate, job=nothing)
  lock(() -> (learn!(gate, memory_snapshot()); gate.running -= 1), gate.lock)
end

"After a job's failure: true if it should run again. Running out of GPU memory raises the per-job estimate."
function retry!(gate::MemoryGate, job, e)
  out_of_memory(e) || return false
  lock(() -> gate.need_gpu *= 1.5, gate.lock)
  GC.gc(); CUDA.functional() && CUDA.reclaim()
  return true
end

end # module Resources
