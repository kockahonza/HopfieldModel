module HopfieldModel

using TensorOperations
using Optim
using OhMyThreads

using Base.Threads

function memories_to_J(ms)
    N = length(ms[1])
    J = fill(0.0, N, N)
    for m in ms
        @tensor J[i, j] += m[i] * m[j]
    end
    J
end
export memories_to_J

randspins(N) = rand([-1, 1], N)
randspins(rng, N) = rand(rng, [-1, 1], N)
export randspins

# General prep
hamiltonian(J, s) = -@tensor s[i] * J[i, j] * s[j]
function single_flip_neighbor!(cur, pro)
    pro .= cur
    pro[rand(eachindex(pro))] *= -1
end
function make_multi_flip_neighbor!(N)
    function (args...)
        for _ in 1:N
            single_flip_neighbor!(args...)
        end
    end
end
export hamiltonian, single_flip_neighbor!, make_multi_flip_neighbor!

function find_many_minima(J, num_starts;
    neighbor=single_flip_neighbor!,
    iterations=100000,
    time_limit=5,
    ntasks=nthreads(),
)
    @assert size(J)[1] == size(J)[2]
    N = size(J)[1]

    sa = SimulatedAnnealing(; neighbor)
    opts = Optim.Options(; iterations, time_limit)

    objs = Vector{Float64}(undef, num_starts)
    ss = Vector{Vector{Int}}(undef, num_starts)
    @tasks for i in 1:num_starts
        @set begin
            ntasks = ntasks
        end
        s0 = rand([-1.0, 1.0], N)
        s = optimize(s -> hamiltonian(J, s), s0, sa, opts)
        if s.termination_code != Optim.TerminationCode.Iterations
            @error "Some runs are taking too long and will have invalid results!"
        end
        objs[i] = s.minimum
        ss[i] = s.minimizer
    end

    objs, ss
end
export find_many_minima

end # module HopfieldModel
