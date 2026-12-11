# Stacked training must be indistinguishable from training each network alone.
using Test, Random, ComponentArrays
include("../src/PINNStudies.jl")
const P = PINNStudies.PINN
const E = PINNStudies.Experiments
const Plugboard = PINNStudies.Plugboard

region_data(region, n, seed) = Plugboard.generate_region_dataset([region], n, 4;
    a0=1f0, a1=0f0, tau_lim=2f0, delta_lim=2f0, rng=MersenneTwister(seed))
small = region_data(:stable_spiral, 6, 1)
large = region_data(:saddle, 9, 2)   # a different size, so the stack has to pad

config(representation; weighting=:uniform) = E.ExperimentConfig(representation=representation, N=4,
    neuron_count=8, maxiters=30, num_points=10, input_encoding=:trace_determinant, metrics_interval=10,
    loss=P.LossConfig(coefficient_weighting=weighting))
members(representation, weightings) = [E.settings_for(config(representation; weighting=w), d; seed_offset=i,
    input_encoding=:trace_determinant) for (i, (w, d)) in enumerate(zip(weightings, (small, large)))]

@testset "stack and unstack are inverse" begin
  nets = [P.initialize_network(s) for s in members(:power_series, (:uniform, :descending))]
  stacked = P.stack_parameters([p for (_, p, _) in nets])
  @test size(stacked.layer_1.weight) == (8, 2, 2) && size(stacked.layer_1.bias) == (8, 1, 2)
  for (m, (_, p, _)) in enumerate(nets)
    @test P.unstack_parameters(stacked, m, p) == p
  end
end

for (representation, weightings) in ((:power_series, (:uniform, :descending)), (:eigenvalue, (:uniform, :uniform)))
  @testset "stacked training equals solo training: $representation" begin
    settings = members(representation, weightings)
    mktempdir() do dir
      solo = [P.train_pinn(s, joinpath(dir, "solo-$i"); run_id="solo-$i", metrics_interval=10, snapshot_epoch_interval=0)
              for (i, s) in enumerate(settings)]
      stacked = P.train_stacked(settings, [joinpath(dir, "stack-$i") for i in eachindex(settings)];
                                run_ids=["stack-$i" for i in eachindex(settings)], metrics_interval=10)
      for (a, b, i) in zip(solo, stacked, eachindex(settings))
        @test b.status === :completed && b.iterations == a.iterations == 30
        @test isapprox(getdata(b.parameters), getdata(a.parameters); rtol=1e-3, atol=1e-5)
        @test getaxes(b.parameters) == getaxes(a.parameters)
        @test length(b.history) == length(a.history)
        @test isapprox([h.total for h in b.history], [h.total for h in a.history]; rtol=1e-3)
        @test isapprox([h.bc for h in b.history], [h.bc for h in a.history]; rtol=1e-3)
        @test readline(joinpath(dir, "stack-$i", "loss.csv")) == readline(joinpath(dir, "solo-$i", "loss.csv"))
        @test isfile(joinpath(dir, "stack-$i", "config.toml"))
      end
    end
  end
end

@testset "only compatible networks share a stack" begin
  mixed = [members(:power_series, (:uniform, :uniform))[1], members(:eigenvalue, (:uniform, :uniform))[1]]
  @test P.stack_key(mixed[1]) != P.stack_key(mixed[2])
  @test_throws ErrorException P.train_stacked(mixed, ["a", "b"]; run_ids=["a", "b"])
  # Weighting, data and seed may differ; the key ignores them.
  @test allequal(P.stack_key, members(:power_series, (:uniform, :descending)))
end
