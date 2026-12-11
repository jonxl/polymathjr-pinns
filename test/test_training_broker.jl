# The broker must hand every caller its own network, trained as if alone, and
# keep one network's failure from reaching the others.
using Test, Random, ComponentArrays, CUDA
include("../src/PINNStudies.jl")
const P = PINNStudies.PINN
const E = PINNStudies.Experiments
const B = PINNStudies.TrainingBroker
const Plugboard = PINNStudies.Plugboard

region_data(region, n, seed) = Plugboard.generate_region_dataset([region], n, 4;
    a0=1f0, a1=0f0, tau_lim=2f0, delta_lim=2f0, rng=MersenneTwister(seed))
settings(rep, data; weighting=:uniform, seed=0) = E.settings_for(E.ExperimentConfig(representation=rep, N=4,
    neuron_count=8, maxiters=20, num_points=10, input_encoding=:trace_determinant,
    loss=P.LossConfig(coefficient_weighting=weighting)), data; seed_offset=seed, input_encoding=:trace_determinant)

requests = [settings(:power_series, region_data(:saddle, 6, 1)),
            settings(:power_series, region_data(:stable_node, 8, 2); weighting=:descending, seed=1),
            settings(:eigenvalue, region_data(:center, 5, 3)),
            settings(:eigenvalue, region_data(:stable_spiral, 7, 4); seed=2)]

@testset "outside a broker, train is train_pinn" begin
  mktempdir() do dir
    a = B.train(requests[1], joinpath(dir, "a"); run_id="a", metrics_interval=10)
    b = P.train_pinn(requests[1], joinpath(dir, "b"); run_id="b", metrics_interval=10, snapshot_epoch_interval=0)
    @test getdata(a.parameters) ≈ getdata(b.parameters)
  end
end

@testset "concurrent requests are stacked and returned to their callers" begin
  mktempdir() do dir
    stacked = B.with_training_broker(gather=0.5) do
      tasks = [Threads.@spawn B.train(s, joinpath(dir, "net-$i"); run_id="net-$i", metrics_interval=10)
               for (i, s) in enumerate(requests)]
      fetch.(tasks)
    end
    for (i, (s, r)) in enumerate(zip(requests, stacked))
      solo = P.train_pinn(s, joinpath(dir, "solo-$i"); run_id="solo-$i", metrics_interval=10, snapshot_epoch_interval=0)
      @test r.run_id == "net-$i"
      @test isapprox(getdata(r.parameters), getdata(solo.parameters); rtol=1e-3, atol=1e-5)
      @test isfile(joinpath(dir, "net-$i", "loss.csv"))
    end
  end
end

@testset "a diverging network fails alone" begin
  poisoned = Dict(k => fill(NaN32, length(v)) for (k, v) in region_data(:saddle, 6, 5))
  pair = [requests[1], settings(:power_series, poisoned; seed=3)]
  mktempdir() do dir
    outcomes = B.with_training_broker(gather=0.5) do
      fetch.([Threads.@spawn(try B.train(s, joinpath(dir, "n$i"); run_id="n$i") catch e e end) for (i, s) in enumerate(pair)])
    end
    @test outcomes[1] isa P.TrainingEvents.TrainingResult && outcomes[1].status === :completed
    # Its stack-mate's NaNs must not stop or change the healthy network's training.
    solo = P.train_pinn(pair[1], joinpath(dir, "solo"); run_id="solo", snapshot_epoch_interval=0)
    @test isapprox(getdata(outcomes[1].parameters), getdata(solo.parameters); rtol=1e-3, atol=1e-5)
    @test outcomes[2] isa ErrorException && occursin("non-finite", outcomes[2].msg)
  end
end

@testset "out-of-memory is recognised through task wrappers" begin
  oom = CUDA.OutOfGPUMemoryError(1024)
  @test B.out_of_memory(oom)
  @test B.out_of_memory(CompositeException([ErrorException("x"), oom]))
  failed = Threads.@spawn throw(oom)
  @test B.out_of_memory(try fetch(failed) catch e e end)
  @test !B.out_of_memory(ErrorException("other"))
end

@testset "max_batch = 1 trains each network alone" begin
  mktempdir() do dir
    r = B.with_training_broker(max_batch=1) do
      B.train(requests[3], joinpath(dir, "one"); run_id="one", metrics_interval=10)
    end
    @test r.status === :completed
  end
end

@testset "train_together: order, concurrency only when stacking, failures after the rest" begin
  function probe()
    running = Threads.Atomic{Int}(0); peak = Threads.Atomic{Int}(0)
    f = x -> (Threads.atomic_max!(peak, Threads.atomic_add!(running, 1) + 1); sleep(0.2);
              Threads.atomic_sub!(running, 1); 10x)
    return f, peak
  end
  f, peak = probe()
  @test B.train_together(f, 1:4) == [10, 20, 30, 40] && peak[] == 1            # no broker: a plain loop
  f, peak = probe()
  @test B.with_training_broker(() -> B.train_together(f, 1:4); max_batch=1) == [10, 20, 30, 40] && peak[] == 1
  f, peak = probe()
  @test B.with_training_broker(() -> B.train_together(f, 1:4)) == [10, 20, 30, 40] && peak[] == 4
  finished = Threads.Atomic{Int}(0)
  g = x -> (x == 1 && error("first fails"); sleep(0.2); Threads.atomic_add!(finished, 1); x)
  @test_throws ErrorException B.with_training_broker(() -> B.train_together(g, 1:3))
  @test finished[] == 2   # the others completed before the failure was raised
end
