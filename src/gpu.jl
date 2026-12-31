# ──────────────────────────────────────────────────────────────────────────────
# GPU support — portable backend layer
# ──────────────────────────────────────────────────────────────────────────────
#
# Vendor packages are loaded through thin package extensions
# (ext/CanapesCUDAExt.jl, ext/CanapesAMDGPUExt.jl) that only supply a
# `GPUBackend` value (device upload, memory hooks, solver capability) built
# with `_gpu_backend`. Everything else — the KernelAbstractions kernels, the
# drivers, the memory guards and the CPU fallbacks — is backend-agnostic and
# can be exercised on the CPU KernelAbstractions backend without any GPU.
#
# Backend selection (`backend=` keyword):
#   - `:cuda` / `:amdgpu`  -> the matching loaded extension
#   - `nothing`            -> inferred from a device-array input, else the
#                             single loaded backend extension (ambiguity errors)
#   - a `GPUBackend` instance -> used as-is
#
# Sparse-to-dense uploads assume canonical CSC (unique (row, col) entries, rows
# strictly increasing per column); unconsolidated duplicates are consolidated
# on the CPU before the scatter kernel runs, so the scatter needs no atomics.

# ── Backend adapter (constructed by backend extensions) ──

"""
    GPUBackend

Concrete GPU backend adapter: a bundle of the backend-specific operations
supplied by a package extension (built with the internal helper
`_gpu_backend`). All driver logic and the portable kernels are shared across
backends.

Fields:

- `to_device(A)` — copy the CPU array `A` to device storage
- `ka_backend` — KernelAbstractions backend, used for device allocation
- `add_diag_kernel`, `compute_B_kernel`, `scatter_kernel` — the portable
  kernels bound to this backend
- `free_memory()` — free device memory in bytes, or `nothing` when unavailable
  (memory guards are then skipped)
- `reclaim()` — allocator cleanup hook, called between large temporaries
- `supports_solver` — whether dense `cholesky`/`inv` run on the device; when
  `false` the driver downloads the Gramian, solves on CPU, and uses the CPU
  weight matrix
"""
struct GPUBackend{F,K,K1,K2,K3,G,R}
    to_device::F
    ka_backend::K
    add_diag_kernel::K1
    compute_B_kernel::K2
    scatter_kernel::K3
    free_memory::G
    reclaim::R
    supports_solver::Bool
end

"""
    to_host(A)

Copy a device array back to a CPU `Array`.
"""
to_host(A::AbstractArray) = Array(A)

"""
    backend_from_array(::Type)

Backend owning an array type (e.g. `CuArray`), or `nothing` for CPU arrays.
Methods are added by the backend extensions.
"""
backend_from_array(::Type)::Union{Nothing,GPUBackend} = nothing

# ── Backend resolution ──

const _GPU_EXTENSIONS = ((:CanapesCUDAExt, :cuda), (:CanapesAMDGPUExt, :amdgpu))

function _extension_backend(extname::Symbol)
    ext = Base.get_extension(@__MODULE__, extname)
    ext === nothing && return nothing
    b = getfield(ext, :BACKEND)
    if !(b isa GPUBackend)
        return nothing
    end
    return b
end

function _loaded_gpu_backends()
    backends = GPUBackend[]
    for (extname, _) in _GPU_EXTENSIONS
        b = _extension_backend(extname)
        b === nothing || push!(backends, b)
    end
    return backends
end

function _symbol_backend(sym::Symbol)
    for (extname, name) in _GPU_EXTENSIONS
        name === sym || continue
        b = _extension_backend(extname)
        if b === nothing
            pkg = sym === :cuda ? "CUDA.jl (`using CUDA`)" :
                  sym === :amdgpu ? "AMDGPU.jl (`using AMDGPU`)" : "the $sym package"
            throw(ArgumentError(
                "GPU backend :$sym is not loaded. Load the backend package first: $pkg."))
        end
        return b
    end
    throw(ArgumentError(
        "Unknown GPU backend :$sym. Supported backends: :cuda (CUDA.jl), :amdgpu (AMDGPU.jl)."))
end

function _resolve_backend(backend; x=nothing)
    inferred = x === nothing ? nothing : backend_from_array(typeof(x))
    if backend !== nothing
        resolved = if backend isa Symbol
            _symbol_backend(backend)
        elseif backend isa GPUBackend
            backend
        else
            throw(ArgumentError(
                "backend must be `nothing`, a `Symbol` (:cuda, :amdgpu), or an " *
                "`GPUBackend`; got $(typeof(backend))"))
        end
        if inferred !== nothing && inferred !== resolved
            throw(ArgumentError(
                "Conflicting GPU backends: the input array lives on backend $(typeof(inferred)) " *
                "but backend was explicitly set to $(typeof(resolved)) / $(repr(backend))."))
        end
        return resolved
    end
    # `backend === nothing`: a device-array input takes priority over the
    # loaded-extension scan.
    inferred !== nothing && return inferred
    loaded = _loaded_gpu_backends()
    isempty(loaded) && throw(ArgumentError(
        "No GPU backend loaded. Install and load CUDA.jl or AMDGPU.jl " *
        "(e.g. `using CUDA` or `using AMDGPU`) before calling the `*_gpu` functions."))
    length(loaded) == 1 && return loaded[1]
    throw(ArgumentError(
        "Multiple GPU backends are loaded (CUDA and AMDGPU); pass `backend=:cuda` or " *
        "`backend=:amdgpu` explicitly."))
end

# ── Portable kernels (KernelAbstractions) ──
#
# The device kernels live in a dedicated submodule: `@kernel` also emits
# GPU-only `gpu__*` codegen functions with untyped contexts that static
# analysis (JET) cannot check meaningfully. Only this submodule is excluded
# from the JET package test; the drivers and adapters stay fully analyzed.

module GPUKernels

using KernelAbstractions

@kernel function _add_diag_kernel!(G, λ)
    i = @index(Global)
    @inbounds G[i, i] += λ
end

@kernel function _compute_B_kernel!(B, P)
    I = @index(Global, Cartesian)
    i = I[1]
    j = I[2]
    @inbounds begin
        if i == j
            B[i, j] = zero(eltype(B))
        else
            B[i, j] = -P[i, j] / P[j, j]
        end
    end
end

@kernel function _scatter_csc_kernel!(D, rows, cols, vals)
    k = @index(Global)
    @inbounds D[rows[k], cols[k]] = vals[k]
end

end # module GPUKernels

function _gpu_add_diag!(b::GPUBackend, G, val)
    n = min(size(G, 1), size(G, 2))
    n > 0 || return G
    b.add_diag_kernel(G, val; ndrange=n)
    return G
end

function _gpu_compute_B!(b::GPUBackend, B, P)
    isempty(B) && return B
    b.compute_B_kernel(B, P; ndrange=size(B))
    return B
end

function _gpu_scatter_csc!(b::GPUBackend, D, rows, cols, vals)
    isempty(vals) && return D
    b.scatter_kernel(D, rows, cols, vals; ndrange=length(vals))
    return D
end

"""
    _gpu_backend(to_device, ka, free_memory, reclaim, supports_solver) -> GPUBackend

Internal constructor used by backend extensions: binds the portable kernels to
the KernelAbstractions backend `ka` and bundles the adapter hooks into a
`GPUBackend`.
"""
function _gpu_backend(to_device, ka::KernelAbstractions.Backend, free_memory,
                      reclaim, supports_solver::Bool)
    return GPUBackend(to_device, ka,
                      GPUKernels._add_diag_kernel!(ka),
                      GPUKernels._compute_B_kernel!(ka),
                      GPUKernels._scatter_csc_kernel!(ka),
                      free_memory, reclaim, supports_solver)
end

# ── Sparse → dense device upload ──

function _is_canonical_csc(X::SparseMatrixCSC)
    rv = rowvals(X)
    @inbounds for j in axes(X, 2)
        rng = nzrange(X, j)
        isempty(rng) && continue
        prev = rv[first(rng)]
        for idx in (first(rng) + 1):last(rng)
            cur = rv[idx]
            cur > prev || return false
            prev = cur
        end
    end
    true
end

function _canonical_csc(X::SparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    _is_canonical_csc(X) && return X
    # consolidate duplicate stored entries (summed) in canonical row order
    I, J, V = findnz(X)
    return sparse(I, J, V, size(X, 1), size(X, 2))
end

function _sparse_to_device_dense(b::GPUBackend, X::SparseMatrixCSC{Tv,Ti},
                                 ::Type{T}) where {Tv,Ti,T}
    Xc = _canonical_csc(X)
    n_users, n_items = size(Xc)
    D = KernelAbstractions.zeros(b.ka_backend, T, n_users, n_items)
    nnz(Xc) == 0 && return D
    rows = Vector{Int}(rowvals(Xc))
    vals = Vector{T}(nonzeros(Xc))
    cols = Vector{Int}(undef, length(vals))
    @inbounds for j in axes(Xc, 2)
        for idx in nzrange(Xc, j)
            cols[idx] = j
        end
    end
    _gpu_scatter_csc!(b, D, b.to_device(rows), b.to_device(cols), b.to_device(vals))
    return D
end

# ── Shared CPU helpers ──

# B = I - P · diag(1/diag(P)), i.e. B_ij = -P_ij / P_jj (i ≠ j), diag(B) = 0.
function _sae_B_from_inv(P::AbstractMatrix{T}) where {T}
    n = size(P, 1)
    B = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n
        inv_pjj = one(T) / P[j, j]
        for i in 1:n
            B[i, j] = -P[i, j] * inv_pjj
        end
        B[j, j] = zero(T)
    end
    return B
end

# Gramian G = F * F' (F is rank × n) computed on the device, returned on CPU.
function _gramian_on_device(b::GPUBackend, factors::Matrix{T}, k::Int) where {T}
    F_dev = b.to_device(factors)
    G_dev = F_dev * F_dev'
    F_dev = nothing
    G = to_host(G_dev)
    G_dev = nothing
    b.reclaim()
    return G
end

# ── ShallowAutoencoder ──

function _fit_sae_gpu!(model::ShallowAutoencoder{T}, X::SparseMatrixCSC{Tv,Ti},
                       b::GPUBackend) where {T,Tv,Ti}
    n_users, n_items = size(X)
    _require_nonempty_dimensions(X, "ShallowAutoencoder-GPU")
    _require_finite_input(X, "ShallowAutoencoder-GPU")
    _require_fit_memory(_fit_memory_estimate(n_items, 4, T), model.max_memory,
                        "ShallowAutoencoder-GPU")

    old_B = model.B
    old_is_fitted = model.is_fitted
    model.is_fitted = false
    try
        model.verbose && @info "[ShallowAutoencoder-GPU] Computing Gramian on device ($(n_items) items)..."

        free_mem = b.free_memory()
        estimated_mem = (n_items * n_items * 3 + n_users * n_items) * sizeof(T)
        if free_mem !== nothing && estimated_mem > free_mem * 0.8
            @warn "[ShallowAutoencoder-GPU] Insufficient GPU memory (need ~$(estimated_mem ÷ 1_000_000)MB, " *
                  "have ~$(free_mem ÷ 1_000_000)MB), falling back to CPU"
            fit!(model, X)
            return model
        end

        # Dense device matrix, generic GEMM and a diagonal-add kernel.
        X_dev = _sparse_to_device_dense(b, X, T)
        G = X_dev' * X_dev
        X_dev = nothing
        b.reclaim()

        _gpu_add_diag!(b, G, model.λ)

        model.verbose && @info "[ShallowAutoencoder-GPU] Computing Cholesky inverse ($(n_items)×$(n_items))..."

        if b.supports_solver
            C = cholesky(Symmetric(G))
            P = inv(C)
            G = nothing
            b.reclaim()
            B_dev = similar(P)
            _gpu_compute_B!(b, B_dev, P)
            P = nothing
            b.reclaim()
            model.B = to_host(B_dev)
            B_dev = nothing
        else
            # Backend has no device Cholesky: solve on CPU.
            G_cpu = to_host(G)
            G = nothing
            b.reclaim()
            model.B = _sae_B_from_inv(inv(cholesky(Symmetric(G_cpu))))
        end
        b.reclaim()

        model.B = Matrix{T}(model.B)
        model.is_fitted = true
        model.verbose && @info "[ShallowAutoencoder-GPU] Done. B matrix: $(n_items)×$(n_items)"
        model
    catch
        model.B = old_B
        model.is_fitted = old_is_fitted
        rethrow()
    end
end

"""
    fit_gpu!(model::ShallowAutoencoder, X; backend=nothing) -> model

GPU-accelerated ShallowAutoencoder fitting: dense Gramian `XᵀX`, Cholesky
inverse and the `B` map run on the device when the backend supports dense
solvers; otherwise the Gramian stays on the device and the inverse is solved on
the CPU. Falls back to `fit!` when the backend reports insufficient free memory.
"""
function fit_gpu!(model::ShallowAutoencoder{T}, X::SparseMatrixCSC{Tv,Ti};
                  backend=nothing) where {T,Tv,Ti}
    b = _resolve_backend(backend)
    _fit_sae_gpu!(model, X, b)
end

# ── CachedALS ──

"""
Per-user/item ALS update with pre-allocated per-thread Gramian and RHS buffers.
Avoids allocation inside the inner loop — critical for performance.
"""
function _ials_update_buffered!(target::Matrix{T}, source::Matrix{T}, R,
                                gramian::Matrix{T}, α::T, k::Int,
                                A_bufs::Vector{Matrix{T}},
                                b_bufs::Vector{Vector{T}},
                                get_range, get_col, get_val) where {T}
    n = size(target, 2)
    nt = length(A_bufs)
    Threads.@threads for chunk in 1:nt
        A = A_bufs[chunk]
        b = b_bufs[chunk]

        for u in _thread_chunk_bounds(chunk, n, nt)

        # A ← gramian (copy into pre-allocated buffer)
        copyto!(A, gramian)
        fill!(b, zero(T))

        @inbounds for idx in get_range(u)
            i = get_col(idx)
            r_ui = get_val(idx)
            c_ui = α * r_ui
            for q in 1:k
                sq = source[q, i]
                b[q] += sq * (one(T) + c_ui)
                for p in 1:k
                    A[p, q] += c_ui * source[p, i] * sq
                end
            end
        end

        # Solve via in-place Cholesky
        x = cholesky!(Symmetric(A)) \ b
        @inbounds for f in 1:k
            target[f, u] = x[f]
        end
        end
    end
end

function _fit_cachedals_gpu!(model::CachedALS{T}, X::SparseMatrixCSC{Tv,Ti},
                             b::GPUBackend; rng::AbstractRNG) where {T,Tv,Ti}
    n_users, n_items = size(X)
    _require_nonempty_dimensions(X, "CachedALS-GPU")
    _require_finite_input(X, "CachedALS-GPU")
    model.solver isa CholeskySolver || throw(ArgumentError(
        "fit_gpu!(CachedALS) supports only CholeskySolver, got $(model.solver)"))

    old_U = model.user_factors
    old_V = model.item_factors
    old_is_fitted = model.is_fitted
    model.is_fitted = false
    try

        k = model.rank
        α = model.α
        λ = model.λ

        U = randn(rng, T, k, n_users) .* T(0.01)
        V = randn(rng, T, k, n_items) .* T(0.01)

        model.verbose && @info "[CachedALS-GPU] Training rank=$k, $(n_users) users × $(n_items) items"

        X_csr = to_csr(X)
        monitor = ConvergenceMonitor{T}(tol=T(model.tol), min_iter=2)

        # Pre-allocate per-thread buffers (avoids allocation inside @threads loop)
        nt = Threads.nthreads()
        A_bufs = [Matrix{T}(undef, k, k) for _ in 1:nt]
        b_bufs = [Vector{T}(undef, k) for _ in 1:nt]

        for iter in 1:model.max_iter
            iter_start = time_ns()

            # ── Update users: fixed item Gramian V * V' on the device ──
            gramian = _gramian_on_device(b, V, k)
            @inbounds for i in 1:k
                gramian[i, i] += λ
            end
            _ials_update_buffered!(U, V, X_csr, gramian, α, k, A_bufs, b_bufs,
                                   u -> nzrange(X_csr, u),
                                   idx -> Int(X_csr.colval[idx]),
                                   idx -> T(X_csr.nzval[idx]))

            # ── Update items: fixed user Gramian U * U' on the device ──
            gramian = _gramian_on_device(b, U, k)
            @inbounds for i in 1:k
                gramian[i, i] += λ
            end
            _ials_update_buffered!(V, U, X, gramian, α, k, A_bufs, b_bufs,
                                   j -> nzrange(X, j),
                                   idx -> Int(rowvals(X)[idx]),
                                   idx -> T(nonzeros(X)[idx]))

            loss = _ials_loss(U, V, X, α, λ)
            iter_seconds = (time_ns() - iter_start) / 1e9
            total_seconds = elapsed_seconds(monitor)

            if model.verbose
                log_iteration("CachedALS-GPU", iter, model.max_iter, Float64(loss),
                              iter_seconds, total_seconds)
            end

            if record!(monitor, loss)
                model.verbose && @info "[CachedALS-GPU] converged at iteration $iter"
                break
            end
        end

        model.user_factors = U
        model.item_factors = V
        model.is_fitted = true
        model
    catch
        model.user_factors = old_U
        model.item_factors = old_V
        model.is_fitted = old_is_fitted
        rethrow()
    end
end

"""
    fit_gpu!(model::CachedALS, X; rng=Random.default_rng(), backend=nothing) -> model

GPU-accelerated CachedALS: the item/user Gramians (`V * V'`, `U * U'`) are
computed on the device and the per-entity Cholesky solves run on the CPU.
Supports `CholeskySolver` only.
"""
function fit_gpu!(model::CachedALS{T}, X::SparseMatrixCSC{Tv,Ti};
                  rng::AbstractRNG=Random.default_rng(),
                  backend=nothing) where {T,Tv,Ti}
    b = _resolve_backend(backend)
    _fit_cachedals_gpu!(model, X, b; rng=rng)
end

# ── WeightedMF ──

function _fit_weightedmf_gpu!(model::WeightedMF{T}, X::SparseMatrixCSC{Tv,Ti},
                              b::GPUBackend; rng::AbstractRNG,
                              U_init, V_init) where {T,Tv,Ti}
    n_users, n_items = size(X)
    _require_nonempty_dimensions(X, "WeightedMF-GPU")
    _require_finite_input(X, "WeightedMF-GPU")
    model.solver isa Union{CholeskySolver, NonNegativeSolver} || throw(ArgumentError(
        "fit_gpu!(WeightedMF) supports only CholeskySolver and NonNegativeSolver, got $(model.solver)"))
    model.feedback == Implicit || throw(ArgumentError(
        "fit_gpu!(WeightedMF) supports only Implicit feedback, got $(model.feedback)"))

    old_U = model.user_factors
    old_V = model.item_factors
    old_is_fitted = model.is_fitted
    model.is_fitted = false
    try

        k = model.rank
        λ = model.λ
        α = model.α

        # Initial factors (same draw sequence as the CPU fit!)
        model.user_factors = isnothing(U_init) ? init_factors(rng, k, n_users) : copy(U_init)
        model.item_factors = isnothing(V_init) ? init_factors(rng, k, n_items) : copy(V_init)

        model.verbose && @info "[WeightedMF-GPU] Training rank=$k, solver=$(model.solver), $(n_users) users × $(n_items) items"

        # Build transpose for row access
        Xt = SparseMatrixCSC(X')

        monitor = ConvergenceMonitor{T}(tol=T(model.tol), min_iter=2)

        # Pre-allocate per-thread buffers
        nt = Threads.nthreads()
        gram_bufs = [Matrix{T}(undef, k, k) for _ in 1:nt]
        rhs_bufs  = [Vector{T}(undef, k) for _ in 1:nt]

        for iter in 1:model.max_iter
            iter_start = time_ns()

            # ── Update users: fix items, item Gramian on the device ──
            _weightedmf_sweep_gpu!(model, Xt, model.user_factors, model.item_factors,
                                   n_users, gram_bufs, rhs_bufs, b)

            # ── Update items: fix users, user Gramian on the device ──
            _weightedmf_sweep_gpu!(model, X, model.item_factors, model.user_factors,
                                   n_items, gram_bufs, rhs_bufs, b)

            loss = _compute_loss(model, X)
            iter_seconds = (time_ns() - iter_start) / 1e9
            total_seconds = elapsed_seconds(monitor)

            if model.verbose
                log_iteration("WeightedMF-GPU", iter, model.max_iter, Float64(loss),
                              iter_seconds, total_seconds)
            end

            if record!(monitor, loss)
                model.verbose && @info "[WeightedMF-GPU] converged at iteration $iter"
                break
            end
        end

        model.is_fitted = true
        model
    catch
        model.user_factors = old_U
        model.item_factors = old_V
        model.is_fitted = old_is_fitted
        rethrow()
    end
end

"""
Single ALS sweep with the Gramian `YᵀY` computed on the device (generic GEMM)
and the per-entity solves on the CPU.
"""
function _weightedmf_sweep_gpu!(
    model::WeightedMF{T},
    A::SparseMatrixCSC,
    factors::Matrix{T},
    fixed::Matrix{T},
    n_entities::Int,
    gram_bufs::Vector{Matrix{T}},
    rhs_bufs::Vector{Vector{T}},
    b::GPUBackend,
) where {T}
    k = model.rank
    λ = model.λ
    α = model.α
    is_implicit = model.feedback == Implicit
    is_nnls = model.solver isa NonNegativeSolver

    # ── YᵀY on the device (full symmetric GEMM) ──
    YtY = _gramian_on_device(b, fixed, k)

    rv = rowvals(A)
    nz = nonzeros(A)

    # ── Per-entity Cholesky solves on CPU with pre-allocated buffers ──
    nt = length(gram_bufs)
    Base.Threads.@threads for chunk in 1:nt
        gram = gram_bufs[chunk]
        rhs = rhs_bufs[chunk]

        for u in _thread_chunk_bounds(chunk, n_entities, nt)

        # gram ← YᵀY + λI
        copyto!(gram, YtY)
        @inbounds for d in 1:k
            gram[d, d] += λ
        end
        fill!(rhs, zero(T))

        for idx in nzrange(A, u)
            i = rv[idx]
            rui = T(nz[idx])
            yi = @view fixed[:, i]

            if is_implicit
                cui = one(T) + α * rui
                BLAS.syr!('U', cui - one(T), yi, gram)
                BLAS.axpy!(cui, yi, rhs)
            else
                BLAS.axpy!(rui, yi, rhs)
            end
        end

        # Mirror upper triangle
        LinearAlgebra.copytri!(gram, 'U')

        if is_nnls
            _nnls_cd!(rhs, YtY, fixed, rv, nz, nzrange(A, u),
                      k, α, λ, is_implicit)
            @inbounds factors[:, u] .= rhs
        else
            # In-place Cholesky solve
            _, info = LAPACK.potrf!('U', gram)
            if info == 0
                LAPACK.potrs!('U', gram, rhs)
                @inbounds for f in 1:k
                    factors[f, u] = rhs[f]
                end
            else
                # Fallback: add more regularization
                @inbounds for d in 1:k
                    gram[d, d] += λ
                end
                LinearAlgebra.copytri!(gram, 'U')
                _, info2 = LAPACK.potrf!('U', gram)
                if info2 == 0
                    LAPACK.potrs!('U', gram, rhs)
                end
                @inbounds for f in 1:k
                    factors[f, u] = rhs[f]
                end
            end
        end
        end
    end
end

"""
    fit_gpu!(model::WeightedMF, X; rng=Random.default_rng(), U_init=nothing, V_init=nothing, backend=nothing) -> model

GPU-accelerated WeightedMF: the item/user Gramians (`YᵀY`) are computed on the
device and the per-entity Cholesky/NNLS solves run on the CPU. Supports
`CholeskySolver` and `NonNegativeSolver` with `Implicit` feedback.
"""
function fit_gpu!(model::WeightedMF{T}, X::SparseMatrixCSC{Tv,Ti};
                  rng::AbstractRNG=Random.default_rng(),
                  U_init::Union{Nothing, Matrix{T}} = nothing,
                  V_init::Union{Nothing, Matrix{T}} = nothing,
                  backend=nothing) where {T,Tv,Ti}
    b = _resolve_backend(backend)
    _fit_weightedmf_gpu!(model, X, b; rng=rng, U_init=U_init, V_init=V_init)
end

# ── score_gpu / recommend_gpu ──

"""
    score_gpu(model, X; backend=nothing) -> Matrix

Compute the full score matrix `U' * V` on the device via a dense GEMM, then
transfer the result back to the CPU. Works for any model with `user_factors`
and `item_factors` fields. `X` may be a CPU matrix or an array on a backend
(whose type selects the backend when `backend=nothing`).

Memory: O(n_users × n_items) on the device. For large problems use
`recommend_gpu`, which batches the scores.
"""
function score_gpu(model, X::AbstractMatrix; backend=nothing)
    _require_fitted(model.is_fitted)
    b = _resolve_backend(backend; x=X)
    T = eltype(model.user_factors)
    n_users = size(model.user_factors, 2)
    n_items = size(model.item_factors, 2)
    size(X, 2) == n_items || throw(DimensionMismatch(
        "X has $(size(X, 2)) items but the fitted model has $n_items"))

    free_mem = b.free_memory()
    needed = (n_users * n_items + size(model.user_factors, 1) * (n_users + n_items)) * sizeof(T)
    if free_mem !== nothing && needed > free_mem * 0.8
        @warn "[score_gpu] Insufficient GPU memory, falling back to CPU"
        return model.user_factors' * model.item_factors
    end

    U_dev = b.to_device(model.user_factors)
    V_dev = b.to_device(model.item_factors)
    S_dev = U_dev' * V_dev
    U_dev = nothing
    V_dev = nothing
    S = to_host(S_dev)
    S_dev = nothing
    b.reclaim()
    return S
end

"""
    recommend_gpu(model, X; k=10, batch_size=0, backend=nothing) -> Matrix{Int}

GPU-accelerated top-k recommendations: scores are computed on the device in
batches (auto-sized from free device memory when available, else a conservative
budget), masking of seen items and top-k selection run on the CPU.

# Arguments
- `k::Int` — number of items to recommend per user
- `batch_size::Int` — users per batch (0 = auto)
"""
function recommend_gpu(model, X::SparseMatrixCSC; k::Int=10, batch_size::Int=0,
                       backend=nothing)
    _require_fitted(model.is_fitted)
    b = _resolve_backend(backend)
    T_elem = eltype(model.user_factors)
    n_users = size(model.user_factors, 2)
    n_items = size(model.item_factors, 2)
    size(X, 2) == n_items || throw(DimensionMismatch(
        "X has $(size(X, 2)) items but the fitted model has $n_items"))
    k_out = min(k, n_items)
    rank = size(model.user_factors, 1)

    # Determine batch size based on device memory (when reported)
    if batch_size <= 0
        free_mem = b.free_memory()
        bytes_per_user = sizeof(T_elem) * n_items
        if free_mem === nothing
            available = 256 * 1024 * 1024  # conservative 256 MiB score budget
        else
            factor_bytes = sizeof(T_elem) * rank * (n_users + n_items)
            available = max(0, floor(Int, free_mem * 0.7) - factor_bytes)
        end
        batch_size = max(1, available ÷ max(1, bytes_per_user))
        batch_size = min(batch_size, n_users)
    end

    # Transfer item factors to the device once
    V_dev = b.to_device(model.item_factors)
    preds = Matrix{Int}(undef, n_users, k_out)

    for batch_start in 1:batch_size:n_users
        batch_end = min(batch_start + batch_size - 1, n_users)
        batch_range = batch_start:batch_end
        batch_n = length(batch_range)

        # Compute scores for this batch on the device
        U_batch_dev = b.to_device(model.user_factors[:, batch_range])
        S_batch_dev = U_batch_dev' * V_dev
        S_batch = to_host(S_batch_dev)
        U_batch_dev = nothing
        S_batch_dev = nothing

        # Mask seen items (CPU — fast O(nnz_batch) operation)
        rv = rowvals(X)
        for j in axes(X, 2)
            for idx in nzrange(X, j)
                u = rv[idx]
                if u in batch_range
                    @inbounds S_batch[u - batch_start + 1, j] = T_elem(-Inf)
                end
            end
        end

        # Top-k selection (CPU, parallelized)
        Threads.@threads for local_u in 1:batch_n
            @inbounds preds[batch_start + local_u - 1, :] .=
                partialsortperm(@view(S_batch[local_u, :]), 1:k_out; rev=true)
        end
    end

    V_dev = nothing
    b.reclaim()
    return preds
end
