# ──────────────────────────────────────────────────────────────────────────────

"""
    PearsonKNN{T} <: AbstractExplicitModel

User-based k-nearest-neighbors rating predictor with overlap-centered Pearson
similarity (Surprise `KNNWithMeans`):

    ŷ_ui = r̄_u + ( Σ_{v ∈ N_k^i(u)} sim(u,v) · (r_vi - r̄_v) ) / Σ_{v} sim(u,v)

The user means absorb rating-scale differences ("generous"/"critical" users).
For every user pair, similarity is the Pearson correlation computed over the
**co-rated items only**:

    sim(u,v) = (n·Σxy - Σx·Σy) / sqrt((n·Σx² - (Σx)²)·(n·Σy² - (Σy)²))

where the sums run over the items rated by both users (`n = |I_uv|`). As in
Surprise, the neighborhood `N_k^i(u)` for predicting item `i` is selected among
the users who rated item `i` (not only a global top-k list), with non-positive
similarities dropped. `min_support` drops pairs with too few co-rated items,
`shrinkage > 0` applies the standard significance weighting
`(n - 1) / (n - 1 + shrinkage)`, and `min_k` controls the fallback to the
plain user mean.

# Reference

User-based Pearson nearest-neighbor prediction originates with Resnick et
al. (1994), "GroupLens: An Open Architecture for Collaborative Filtering of
Netnews" (ACM CSCW). The overlap-centered correlation and per-item neighborhood
match Surprise's `KNNWithMeans`; the implementation processes users in
memory-bounded blocks and never materializes a dense user × user similarity
matrix for prediction.

# Constructor
```julia
PearsonKNN(; k=40, min_k=1, min_support=1, shrinkage=0.0, verbose=true)
```

# Example
```julia
julia> using SparseArrays, Random

julia> X = sprand(MersenneTwister(1), 100, 50, 0.2); nonzeros(X) .= 1 .+ 4 .* rand(MersenneTwister(2), nnz(X));

julia> model = PearsonKNN(k=20, verbose=false);

julia> fit!(model, X);

julia> size(predict(model, X))
(100, 50)
```
"""
mutable struct PearsonKNN{T<:AbstractFloat} <: AbstractExplicitModel
    const k::Int
    const min_k::Int
    const min_support::Int
    const shrinkage::T
    const verbose::Bool
    user_mean::Vector{T}
    centered::SparseMatrixCSC{T,Int}          # r_ui - r̄_u
    neighbors::Vector{Vector{Pair{Int,T}}}    # global top-k positive (v, sim)
    is_fitted::Bool
end

function PearsonKNN(;
    k::Int = 40,
    min_k::Int = 1,
    min_support::Int = 1,
    shrinkage::Float64 = 0.0,
    verbose::Bool = true,
    T::Type{<:AbstractFloat} = Float32,
)
    k >= 1 || throw(ArgumentError("k must be ≥ 1, got $k"))
    min_k >= 1 || throw(ArgumentError("min_k must be ≥ 1, got $min_k"))
    min_support >= 1 || throw(ArgumentError("min_support must be ≥ 1, got $min_support"))
    shrinkage >= 0.0 || throw(ArgumentError("shrinkage must be non-negative, got $shrinkage"))
    PearsonKNN{T}(k, min_k, min_support, T(shrinkage), verbose, T[],
                  spzeros(T, 0, 0), Vector{Pair{Int,T}}[], false)
end

# Six overlap statistics for a block of target users against all users, using
# globally centered ratings C (Pearson is shift-invariant) and support S:
#   N    = S*S'      |I_u ∩ I_v|
#   SX   = C*S'      Σ_{i∈I_uv} c_ui
#   SY   = S*C'      Σ_{i∈I_uv} c_vi
#   SXY  = C*C'      Σ_{i∈I_uv} c_ui c_vi
#   SX2  = C²*S'     Σ_{i∈I_uv} c_ui²
#   SY2  = S*C²'     Σ_{i∈I_uv} c_vi²
function _pearson_block_stats(
    C::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    C2::SparseMatrixCSC{T,Int}, rows::AbstractVector{<:Integer},
) where {T}
    Cb = SparseMatrixCSC{T,Int}(C[rows, :])
    Sb = SparseMatrixCSC{T,Int}(S[rows, :])
    C2b = SparseMatrixCSC{T,Int}(C2[rows, :])
    N = Matrix{T}(Sb * S')
    SX = Matrix{T}(Cb * S')
    SY = Matrix{T}(Sb * C')
    SXY = Matrix{T}(Cb * C')
    SX2 = Matrix{T}(C2b * S')
    SY2 = Matrix{T}(Sb * C2')
    (N=N, SX=SX, SY=SY, SXY=SXY, SX2=SX2, SY2=SY2)
end

@inline function _pearson_similarity(
    n::T, sx::T, sy::T, sxy::T, sx2::T, sy2::T,
    min_support::Int, shrinkage::T,
) where {T}
    n < min_support && return zero(T)
    num = n * sxy - sx * sy
    vx = n * sx2 - sx * sx
    vy = n * sy2 - sy * sy
    (vx <= zero(T) || vy <= zero(T)) && return zero(T)
    sim = num / sqrt(vx * vy)
    if shrinkage > zero(T)
        denom = (n - one(T)) + shrinkage
        denom > zero(T) && (sim *= (n - one(T)) / denom)
    end
    sim
end

function fit!(model::PearsonKNN{T}, X::SparseMatrixCSC{Tv,Ti};
              rng::AbstractRNG=Random.default_rng(),
              callbacks::Vector{<:AbstractCallback}=AbstractCallback[]) where {T,Tv,Ti}
    n_users, n_items = size(X)
    _require_nonempty_dimensions(X, "PearsonKNN")
    _require_finite_input(X, "PearsonKNN")
    old = (model.user_mean, model.centered, model.neighbors)
    model.is_fitted = false
    run_callbacks_train_begin(callbacks, model)
    try
    # user means and centered matrix C = X with rows shifted by r̄_u
    user_mean = zeros(T, n_users)
    X_csr = to_csr(X)
    @inbounds for u in 1:n_users
        s = zero(T); c = 0
        for idx in nzrange(X_csr, u)
            s += T(X_csr.nzval[idx]); c += 1
        end
        c > 0 && (user_mean[u] = s / c)
    end
    centered = SparseMatrixCSC(n_users, n_items, X.colptr, rowvals(X),
                               [T(nonzeros(X)[idx]) - user_mean[rowvals(X)[idx]]
                                for idx in 1:nnz(X)])

    C = centered
    S = SparseMatrixCSC(n_users, n_items, C.colptr, rowvals(C),
                        fill!(similar(nonzeros(C)), one(T)))
    C2 = SparseMatrixCSC(n_users, n_items, C.colptr, rowvals(C),
                         [v * v for v in nonzeros(C)])

    neighbors = Vector{Vector{Pair{Int,T}}}(undef, n_users)
    k_eff = min(model.k, n_users - 1)
    # Bound the six dense B × n_users statistics blocks to ~32 MB.
    block_size = max(1, min(n_users, fld(32 * 1024^2,
                                         max(1, 6 * n_users * sizeof(T)))))
    hv = fill(T(-Inf), max(k_eff, 1))
    hi = zeros(Int, max(k_eff, 1))

    for first in 1:block_size:n_users
        rows = first:min(first + block_size - 1, n_users)
        st = _pearson_block_stats(C, S, C2, rows)
        for (local_u, u) in enumerate(rows)
            fill!(hv, T(-Inf))
            @inbounds for v in 1:n_users
                v == u && continue
                sim = _pearson_similarity(
                    st.N[local_u, v], st.SX[local_u, v], st.SY[local_u, v],
                    st.SXY[local_u, v], st.SX2[local_u, v], st.SY2[local_u, v],
                    model.min_support, model.shrinkage,
                )
                sim > zero(T) && _heap_insert_topk!(hv, hi, sim, v, k_eff)
            end

            sims = Pair{Int,T}[]
            if k_eff > 0
                sizehint!(sims, k_eff)
                for e in 1:k_eff
                    hv[e] > T(-Inf) && push!(sims, hi[e] => hv[e])
                end
                sort!(sims; by=last, rev=true)
            end
            neighbors[u] = length(sims) < model.min_k ? Pair{Int,T}[] : sims
        end
    end

    model.user_mean = user_mean
    model.centered = centered
    model.neighbors = neighbors
    model.is_fitted = true
    model
    catch
        model.user_mean, model.centered, model.neighbors = old
        model.is_fitted = false
        rethrow()
    finally
        run_callbacks_train_end(callbacks, model)
    end
end

# Compute prediction rows for a subset of users, using the same per-item
# neighborhood selection as Surprise KNNWithMeans: for each target item, the
# top-k positive-similarity users among those who rated that item.
function _pearson_predict_rows(model::PearsonKNN{T}, users::AbstractVector{<:Integer}) where {T}
    n_users = length(model.user_mean)
    n_items = size(model.centered, 2)
    n_targets = length(users)
    P = Matrix{T}(undef, n_targets, n_items)
    n_targets == 0 && return P

    C = model.centered
    S = SparseMatrixCSC(n_users, n_items, C.colptr, rowvals(C),
                        fill!(similar(nonzeros(C)), one(T)))
    C2 = SparseMatrixCSC(n_users, n_items, C.colptr, rowvals(C),
                         [v * v for v in nonzeros(C)])
    C_csr = to_csr(C)
    rater_count = Vector{Int}(undef, n_items)
    @inbounds for j in 1:n_items
        rater_count[j] = Int(C.colptr[j + 1] - C.colptr[j])
    end
    base_target = Vector{Int}(undef, n_items)
    base_unfilled = 0
    @inbounds for i in 1:n_items
        base_target[i] = min(model.k, rater_count[i])
        base_target[i] > 0 && (base_unfilled += 1)
    end

    block_size = max(1, min(n_targets, fld(32 * 1024^2,
                                            max(1, 6 * n_users * sizeof(T)))))
    sims = Vector{T}(undef, n_users)
    target = Vector{Int}(undef, n_items)
    num = Vector{T}(undef, n_items)
    den = Vector{T}(undef, n_items)
    cnt = Vector{Int}(undef, n_items)

    for bfirst in 1:block_size:n_targets
        brange = bfirst:min(bfirst + block_size - 1, n_targets)
        block_users = @view users[brange]
        st = _pearson_block_stats(C, S, C2, block_users)
        for (local_u, target_pos) in enumerate(brange)
            u = Int(users[target_pos])
            # similarity row against all users
            @inbounds for v in 1:n_users
                if v == u
                    sims[v] = T(-Inf)
                else
                    sims[v] = _pearson_similarity(
                        st.N[local_u, v], st.SX[local_u, v], st.SY[local_u, v],
                        st.SXY[local_u, v], st.SX2[local_u, v], st.SY2[local_u, v],
                        model.min_support, model.shrinkage,
                    )
                end
            end
            cand = Int[]
            sizehint!(cand, n_users - 1)
            @inbounds for v in 1:n_users
                sims[v] > zero(T) && push!(cand, v)
            end
            sort!(cand; by=v -> sims[v], rev=true)

            copyto!(target, base_target)
            unfilled = base_unfilled
            @inbounds for idx in nzrange(C_csr, u)
                i = Int(C_csr.colval[idx])
                if target[i] > 0
                    target[i] -= 1
                    target[i] == 0 && (unfilled -= 1)
                end
            end
            fill!(num, zero(T))
            fill!(den, zero(T))
            fill!(cnt, 0)

            @inbounds for v in cand
                s = sims[v]
                for idx in nzrange(C_csr, v)
                    i = Int(C_csr.colval[idx])
                    t = target[i]
                    if cnt[i] < t
                        num[i] += s * C_csr.nzval[idx]
                        den[i] += s
                        c_new = cnt[i] + 1
                        cnt[i] = c_new
                        if c_new == t
                            unfilled -= 1
                        end
                    end
                end
                unfilled == 0 && break
            end

            μu = model.user_mean[u]
            @inbounds for i in 1:n_items
                if cnt[i] >= model.min_k && den[i] > zero(T)
                    P[target_pos, i] = μu + num[i] / den[i]
                else
                    P[target_pos, i] = μu
                end
            end
        end
    end
    P
end

function predict(model::PearsonKNN{T}, X::SparseMatrixCSC) where {T}
    _require_fitted(model.is_fitted)
    n_u, n_i = size(X)
    n_u == length(model.user_mean) || throw(DimensionMismatch(
        "X has $n_u users but the fitted model has $(length(model.user_mean))"))
    n_i == size(model.centered, 2) || throw(DimensionMismatch(
        "X has $n_i items but the fitted model has $(size(model.centered, 2))"))
    _pearson_predict_rows(model, collect(1:n_u))
end

score(model::PearsonKNN{T}, X::SparseMatrixCSC) where {T} = predict(model, X)

function score(model::PearsonKNN{T}, user_indices::AbstractVector{<:Integer},
               item_indices::AbstractVector{<:Integer}) where {T}
    _require_fitted(model.is_fitted)
    length(user_indices) == length(item_indices) ||
        throw(DimensionMismatch("user_indices and item_indices must have the same length"))
    n_users = length(model.user_mean)
    n_items = size(model.centered, 2)
    isempty(user_indices) && return T[]
    all(1 .<= user_indices .<= n_users) || throw(ArgumentError(
        "user indices must be in 1:$n_users"))
    all(1 .<= item_indices .<= n_items) || throw(ArgumentError(
        "item indices must be in 1:$n_items"))
    uniq_users = sort!(unique(Int.(user_indices)))
    P = _pearson_predict_rows(model, uniq_users)
    user_row = Dict(u => i for (i, u) in enumerate(uniq_users))
    T[P[user_row[Int(u)], Int(i)] for (u, i) in zip(user_indices, item_indices)]
end
