# =============================================================================
# architectures/stacked_training.jl — train many networks in one batched pass.
#
# Included in module PINN. A stack is M networks of one architecture whose layer
# weights are held as (out, in, M) arrays; one batched matrix multiply per layer
# runs all of them. Each network keeps its own initial weights (its own seed), its
# own training equations, coefficient weighting and loss weights.
#
# Why this is exact: the optimised objective is the SUM of the networks' own
# objectives, so each network's gradient is the gradient of its own objective, and
# Adam updates every parameter elementwise. A stacked network therefore follows the
# same trajectory it would alone, up to floating-point summation order.
#
# A network whose loss or gradient turns non-finite is marked dead and its gradient
# slice is zeroed from then on. Without that, the solver skips the whole update
# whenever any gradient entry is non-finite, freezing every network in the stack.
# =============================================================================

network_activation(settings) = settings.model.activation === :sigmoid ? Lux.σ :
                               settings.model.activation === :tanh ? tanh : Lux.relu

"""
    stack_key(settings) → Tuple

Networks can share one stack exactly when their keys are equal: the same
representation, layer widths, activation, input encoding, collocation grid,
degree and iteration count. Training data, seed, coefficient weighting and
loss weights may all differ within a stack.
"""
stack_key(s::PINNSettings) = (s.representation, io_dims(s), Tuple(s.model.hidden_widths), s.model.activation,
                              s.input_encoding, Tuple(Float32.(collect(s.xs))), Float32(s.x_left), Float32(s.x_right),
                              s.n_terms_for_power_series, s.num_supervised, s.maxiters_lbfgs)

"Stack per-network Lux parameters into one set whose weights are (out, in, M) and biases (out, 1, M)."
function stack_parameters(ps::AbstractVector)
  layers = keys(first(ps))
  stacked = map(layers) do layer
    (weight = cat((getproperty(p, layer).weight for p in ps)...; dims=3),
     bias = cat((reshape(getproperty(p, layer).bias, :, 1) for p in ps)...; dims=3))
  end
  return ComponentArray(NamedTuple{layers}(stacked))
end

"Network `m` of a stack, as ordinary Lux parameters laid out like `template`."
function unstack_parameters(P, m::Integer, template)
  layers = keys(template)
  single = map(layer -> (weight = getproperty(P, layer).weight[:, :, m],
                         bias = vec(getproperty(P, layer).bias[:, 1, m])), layers)
  return ComponentArray(getdata(ComponentArray(NamedTuple{layers}(single))), getaxes(template))
end

"Run every network of the stack on its own inputs: `X` is (in, n, M), the result (out, n, M)."
function stacked_forward(P, X, activation)
  layers = keys(P)
  h = X
  for (i, layer) in enumerate(layers)
    h = Lux.batched_matmul(getproperty(P, layer).weight, h) .+ getproperty(P, layer).bias
    i < length(layers) && (h = activation.(h))
  end
  return h
end

"For each network of a stack, whether every entry of its slice of `G` is finite."
finite_slices(G, M) = reduce(.&, (vec(Array(all(isfinite, getproperty(getproperty(G, layer), field); dims=(1, 2))))
                                  for layer in keys(G) for field in (:weight, :bias)); init=trues(M))

"Zero the gradient slices of networks that are not `alive`, whatever values they hold."
function zero_dead_slices!(G, alive, to_device_fn)
  all(alive) && return G
  keep = to_device_fn(Float32.(reshape(alive, 1, 1, :)))
  for layer in keys(G), field in (:weight, :bias)
    slice = getproperty(getproperty(G, layer), field)
    slice .= ifelse.(keep .!= 0, slice, zero(eltype(slice)))   # exact zero even where the slice is NaN
  end
  return G
end

"""
    train_stacked(settings_list, output_dirs; run_ids, metrics_interval=100, on_interrupts) → Vector{TrainingResult}

Train every network described by `settings_list` together, in one optimisation.
All settings must share a `stack_key`. Each network writes the same artifacts to
its own folder as `train_pinn` (resolved settings, `status.json`, `loss.csv`) and
gets back the same kind of result. A network whose parameters end up non-finite
is returned with status `:failed`; the others are unaffected.
"""
function train_stacked(settings_list::AbstractVector{<:PINNSettings}, output_dirs::AbstractVector;
                       run_ids::AbstractVector, metrics_interval::Int=100,
                       on_interrupts::AbstractVector=fill(nothing, length(settings_list)))
  M = length(settings_list)
  M >= 1 && length(output_dirs) == M && length(run_ids) == M && length(on_interrupts) == M ||
    error("train_stacked: one settings, output folder, run id and interrupt handler per network")
  allequal(stack_key, settings_list) ||
    error("train_stacked: networks differ in representation, layer widths, activation, inputs, collocation grid, degree or iterations")
  metrics_interval > 0 || error("metrics_interval must be positive")
  all(s -> !isempty(s.ode_matrices), settings_list) || error("Training dataset is empty")

  ref = first(settings_list)
  use_gpu = GPUUtils.is_gpu_available()
  to_device_fn = x -> GPUUtils.to_device(x; gpu=use_gpu)
  weights = objective_weights.(settings_list)
  for (s, dir, w) in zip(settings_list, output_dirs, weights)
    write_resolved_settings(dir, s; weights=w, batch_size=0, metrics_interval, checkpoint_epochs=0)
  end

  # Each network starts from its own seed, exactly as it would alone.
  nets = [initialize_network(s) for s in settings_list]
  P0 = stack_parameters([p for (_, p, _) in nets])
  P0 = use_gpu ? CUDA.cu(P0) : P0

  # One bin holding every network's equations, network after network. Shorter
  # datasets are padded with copies of their first equation at weight zero, so
  # each network averages over exactly its own equations.
  datasets = [collect(s.ode_matrices) for s in settings_list]
  nbmax = maximum(length, datasets)
  items = reduce(vcat, [vcat(d, fill(first(d), nbmax - length(d))) for d in datasets])
  buf = ref.representation === :eigenvalue ?
    precompute_batch_eig_buffers(ref, items, use_gpu, to_device_fn) :
    precompute_batch_buffers(ref, items, use_gpu, to_device_fn)
  column(f) = to_device_fn(reshape(Float32[f(j, m) for j in 1:nbmax, m in 1:M], 1, :))
  colweight = column((j, m) -> j <= length(datasets[m]) ? 1f0 / length(datasets[m]) : 0f0)
  variation = column((_, m) -> settings_list[m].loss.coefficient_weighting === :descending)
  w_pde, w_ic, w_sup = (to_device_fn(Float32[getfield(w, k) for w in weights]) for k in (:pde, :ic, :supervised))
  X3 = reshape(buf.X, size(buf.X, 1), nbmax, M)
  activation = network_activation(ref)

  # Each network's weighted objective and raw loss terms, as length-M vectors.
  function network_losses(P)
    inputs, cw, var = Zygote.ignore(() -> (X3, colweight, variation))
    O = stacked_forward(P, inputs, activation)
    O = reshape(O, size(O, 1), nbmax * M)
    cols = buf isa BatchEigBuffers ? batched_eigenvalue_columns(O, buf) :
                                     batched_power_series_columns(O, buf; variation=var)
    pde, bc, sup = map(c -> vec(sum(reshape(c .* cw, nbmax, M); dims=1)), cols)
    return w_pde .* pde .+ w_ic .* bc .+ w_sup .* sup, pde, bc, sup
  end

  latest = Ref{Any}(nothing)
  alive = trues(M)
  objective(P, _...) = sum(first(network_losses(P)))

  # Loss and gradient in one pass. Dead networks contribute neither, so the solver
  # never sees a non-finite gradient and keeps updating the live ones.
  function loss_and_gradient!(G, P, _...)
    (_, terms), grads = Zygote.withgradient(P) do P
      total, pde, bc, sup = network_losses(P)
      return sum(total), (total, bc, pde, sup)
    end
    latest[] = Array.(terms)
    copyto!(G, only(grads))
    alive .&= isfinite.(latest[][1]) .& finite_slices(G, M)
    zero_dead_slices!(G, alive, to_device_fn)
    return sum(latest[][1][alive]; init=0f0)
  end

  logged_iterations = Int[]
  logged = Vector{Any}()
  iteration_count = Ref(0)
  latest_params = Ref{Any}(P0)
  function callback(state, _)
    latest_params[] = state.u
    it = Int(state.iter)
    it <= iteration_count[] && return false   # the solver may report its last iteration twice
    iteration_count[] = it
    if it % metrics_interval == 0 || it == 1 || it == ref.maxiters_lbfgs
      push!(logged_iterations, it)
      push!(logged, latest[])
    end
    return false
  end

  @info "Training $M stacked $(ref.representation) networks (device: $(use_gpu ? "GPU" : "CPU"))"
  problem = OptimizationProblem(OptimizationFunction(objective, Optimization.AutoZygote(); fg=loss_and_gradient!), P0)
  status = :completed
  solution = try
    solve(problem, OptimizationOptimisers.Adam(0.001f0); callback, maxiters=ref.maxiters_lbfgs)
  catch e
    e isa InterruptException || rethrow()
    status = :interrupted
    (u = latest_params[],)
  end
  P = ComponentArray(Array(getdata(solution.u)), getaxes(solution.u))

  return map(1:M) do m
    coeff_net, template, st = nets[m]
    p = unstack_parameters(P, m, template)
    network_status = alive[m] && all(isfinite, p) ? status : :failed
    history = [(total=row[1][m], bc=row[2][m], pde=row[3][m], supervised=row[4][m]) for row in logged]
    result = TrainingResult(p, coeff_net, st, run_ids[m], history, network_status, iteration_count[])
    if network_status === :interrupted && on_interrupts[m] !== nothing
      on_interrupts[m](p, iteration_count[], coeff_net, st, run_ids[m])
    end
    write_training_artifacts(output_dirs[m], (kind=:finished, result=result, iterations=logged_iterations,
                                              objective_weights=weights[m]))
    # Which networks shared this pass: stacking changes only floating-point rounding,
    # and this records where such differences between runs can come from.
    open(io -> JSON.print(io, Dict("networks" => M, "position" => m, "members" => collect(String.(run_ids))), 2),
         joinpath(output_dirs[m], "stack.json"), "w")
    result
  end
end
