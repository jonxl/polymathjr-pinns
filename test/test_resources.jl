# Admission by memory: never past the cap, never stuck, out-of-memory jobs retried.
using Test, CUDA
include("../src/PINNStudies.jl")
const R = PINNStudies.RunManagement
const Res = PINNStudies.Resources

jobs(n) = [(output_dir="job$i", device_id=1) for i in 1:n]
function probe()
  running = Threads.Atomic{Int}(0); peak = Threads.Atomic{Int}(0)
  work = _ -> (Threads.atomic_max!(peak, Threads.atomic_add!(running, 1) + 1); sleep(0.3); Threads.atomic_sub!(running, 1))
  return work, peak
end

@testset "memory snapshot" begin
  s = Res.memory_snapshot()
  @test 0 < s.host_free <= s.host_total
  @test CUDA.functional() ? 0 < s.gpu_free <= s.gpu_total : s.gpu_total == 0
end

@testset "a memory gate respects its cap" begin
  work, peak = probe()
  R.run_jobs(work, jobs(5); gate=Res.MemoryGate(limit=2, poll=0.05))
  @test 1 <= peak[] <= 2
end

@testset "a job that can never fit still runs, one at a time" begin
  work, peak = probe()
  R.run_jobs(work, jobs(3); gate=Res.MemoryGate(need_host=1e18, poll=0.05))
  @test peak[] == 1
end

@testset "running out of GPU memory resets and retries the job" begin
  gate = Res.MemoryGate(poll=0.05)
  need = gate.need_gpu
  attempts = Dict{String,Int}(); resets = String[]; l = ReentrantLock()
  work = job -> begin
    n = lock(() -> attempts[job.output_dir] = get(attempts, job.output_dir, 0) + 1, l)
    job.output_dir == "job2" && n == 1 && throw(CUDA.OutOfGPUMemoryError(1))
  end
  R.run_jobs(work, jobs(3); gate, reset=job -> lock(() -> push!(resets, job.output_dir), l))
  @test attempts == Dict("job1" => 1, "job2" => 2, "job3" => 1)
  @test resets == ["job2"]
  @test gate.need_gpu > need
  # Other failures are not retried.
  failing = _ -> error("not a memory problem")
  @test_throws ErrorException R.run_jobs(failing, jobs(1); gate=Res.MemoryGate(poll=0.05))
end
