# =============================================================================
# utils/training_broker.jl — gather training requests into GPU-filling stacks.
#
# Experiments ask for one network at a time through `train`. Inside
# `with_training_broker`, those requests — from every concurrently running job —
# are queued. Requests that arrive together and share a `PINN.stack_key` are
# trained as one stack by `PINN.train_stacked`; each caller gets back the same
# result `train_pinn` would have returned. Outside a broker, `train` is simply
# `train_pinn`.
#
# One stack of each kind trains at a time: while it runs, new requests of that kind
# wait and join the next stack, so stacks grow to whatever arrives while the GPU is
# busy. Different kinds (e.g. eigenvalue and power series) train side by side.
#
# A stack too large for the GPU is halved and re-queued, and the halved size is
# remembered for that kind of network. A network that diverges fails only its own
# request.
# =============================================================================

module TrainingBroker

using Base.ScopedValues: ScopedValue, with
using CUDA

if isdefined(parentmodule(@__MODULE__), :PINN)
  import ..PINN
else
  include("../architectures/PINN.jl")
end
if isdefined(parentmodule(@__MODULE__), :Resources)
  import ..Resources
else
  include("resources.jl")
end
using .Resources: out_of_memory

export with_training_broker, train, train_together

struct Request
  settings::Any
  output_dir::String
  run_id::String
  metrics_interval::Int
  on_interrupt::Any
  reply::Channel{Any}
end

# Sent by a finished stack so the dispatcher can start the next one of its kind.
struct StackDone
  key::Any
end

struct Broker
  queue::Channel{Any}            # Requests and StackDone notices
  max_batch::Int                 # most networks per stack
  gather::Float64                # seconds a request may wait for company before its stack starts
  limits::Dict{Any,Int}          # smaller stack sizes learned from out-of-memory errors, per stack key
  lock::ReentrantLock
  device::Any                    # the CUDA device stacks run on, or nothing
end

const ACTIVE = ScopedValue{Union{Nothing,Broker}}(nothing)

"""
    with_training_broker(f; max_batch=0, gather=1.0)

Run `f()` with every `train` call inside it — in any task it starts — routed
through a broker. `max_batch` caps networks per stack (0: no cap; 1: no stacking).
`gather` is how long an idle kind of network waits for more requests before its
stack starts; while a stack of that kind is training, requests wait for it anyway.
"""
function with_training_broker(f; max_batch::Integer=0, gather::Real=1.0)
  max_batch >= 0 && gather >= 0 || error("max_batch and gather must be nonnegative")
  broker = Broker(Channel{Any}(Inf), max_batch == 0 ? typemax(Int) : max_batch, gather,
                  Dict{Any,Int}(), ReentrantLock(), CUDA.functional() ? CUDA.device() : nothing)
  dispatcher = Threads.@spawn dispatch(broker)
  try
    return with(f, ACTIVE => broker)
  finally
    close(broker.queue)
    wait(dispatcher)
  end
end

"""
    train(settings, output_dir; run_id, metrics_interval=100, on_interrupt=nothing) → TrainingResult

Train one network. Inside a broker the request may share a stack with others;
otherwise, or when stacking is off, it is trained alone by `PINN.train_pinn`.
"""
function train(settings, output_dir; run_id::AbstractString, metrics_interval::Int=100, on_interrupt=nothing)
  broker = ACTIVE[]
  if broker === nothing || broker.max_batch == 1
    return PINN.train_pinn(settings, output_dir; run_id=String(run_id), metrics_interval, on_interrupt,
                           write_loss_csv=true, snapshot_epoch_interval=0)
  end
  request = Request(settings, String(output_dir), String(run_id), metrics_interval, on_interrupt, Channel{Any}(1))
  put!(broker.queue, request)
  reply = take!(request.reply)
  reply isa Exception && throw(reply)
  return reply
end

"""
    train_together(f, items) → Vector

Call `f(item)` for every item and return the results in order; each call is meant
to train one network (through `train`). Inside a stacking broker the calls run at
once, so their networks can share stacks. Otherwise they run one after another,
exactly as a loop would. If any call fails, the others still finish first; then
the first failure is raised.
"""
function train_together(f, items)
  broker = ACTIVE[]
  (broker === nothing || broker.max_batch == 1) && return map(f, items)
  tasks = [Threads.@spawn f(item) for item in items]
  outcomes = map(tasks) do task
    try
      fetch(task)
    catch e
      e isa TaskFailedException ? e.task.exception : e
    end
  end
  failure = findfirst(o -> o isa Exception, outcomes)
  failure === nothing || throw(outcomes[failure])
  return outcomes
end

# Hold requests per kind; start a kind's stack when none of that kind is training
# and it is full or its oldest request has waited `gather` seconds.
function dispatch(broker::Broker)
  waiting = Dict{Any,Vector{Tuple{Float64,Request}}}()
  training = Set{Any}()
  stacks = Task[]
  while true
    event = try
      isempty(waiting) ? take!(broker.queue) : next_event(broker.queue, 0.02)
    catch e
      e isa InvalidStateException || rethrow()
      break   # closed and empty: every caller has its result
    end
    if event isa Request
      push!(get!(waiting, (PINN.stack_key(event.settings), event.metrics_interval), []), (time(), event))
    elseif event isa StackDone
      delete!(training, event.key)
    end
    for (key, queued) in collect(waiting)
      key in training && continue
      limit = lock(() -> min(broker.max_batch, get(broker.limits, key, typemax(Int))), broker.lock)
      length(queued) >= limit || time() - first(queued)[1] >= broker.gather || continue
      stack = [r for (_, r) in queued[1:min(end, limit)]]
      deleteat!(queued, 1:length(stack))
      isempty(queued) && delete!(waiting, key)
      push!(training, key)
      push!(stacks, Threads.@spawn train_stack(broker, key, stack))
    end
  end
  foreach(wait, stacks)
end

"The next queued event, or `nothing` after `timeout` seconds without one."
function next_event(queue, timeout)
  deadline = time() + timeout
  while !isready(queue)
    isopen(queue) || return take!(queue)   # closed: take! throws once it is empty
    time() >= deadline && return nothing
    sleep(0.005)
  end
  return take!(queue)
end

function train_stack(broker::Broker, key, requests::Vector{Request})
  broker.device === nothing || CUDA.device!(broker.device)
  results = try
    @info "Training a stack of $(length(requests)) networks" first_run=first(requests).run_id
    PINN.train_stacked([r.settings for r in requests], [r.output_dir for r in requests];
                       run_ids=[r.run_id for r in requests], metrics_interval=first(requests).metrics_interval,
                       on_interrupts=[r.on_interrupt for r in requests])
  catch e
    if out_of_memory(e) && length(requests) > 1
      half = cld(length(requests), 2)
      lock(() -> broker.limits[key] = min(get(broker.limits, key, typemax(Int)), half), broker.lock)
      @warn "Stack of $(length(requests)) networks did not fit on the GPU; retrying at most $half per stack"
      GC.gc(); CUDA.functional() && CUDA.reclaim()
      foreach(r -> put!(broker.queue, r), requests)
      put!(broker.queue, StackDone(key))
    else
      put!(broker.queue, StackDone(key))
      foreach(r -> put!(r.reply, e), requests)
    end
    return
  end
  put!(broker.queue, StackDone(key))   # before replying: the queue closes once every caller has its result
  for (r, result) in zip(requests, results)
    put!(r.reply, result.status === :failed ?
      ErrorException("Training diverged: $(r.run_id) reached a non-finite loss or gradient") : result)
  end
end

end # module TrainingBroker
