# test/test_gpu.jl — GPU backend layer tests
#
# The generic GPU layer (src/gpu.jl) is backend-agnostic: a CPU reference
# backend built on KernelAbstractions' CPU backend and plain Arrays exercises
# the portable kernels, drivers and fallback paths in every run — no GPU
# required. Real GPU backends (CUDA, AMDGPU) re-run the same suite when a
# functional device is available.

import KernelAbstractions

# ── CPU reference backends (no GPU required) ──

const TEST_CPU_BACKEND = Canapes._gpu_backend(
    copy,
    KernelAbstractions.CPU(),
    () -> nothing,
    () -> nothing,
    true,
)

const NO_SOLVER_BACKEND = Canapes._gpu_backend(
    copy,
    KernelAbstractions.CPU(),
    () -> nothing,
    () -> nothing,
    false,
)

const TINY_MEMORY_BACKEND = Canapes._gpu_backend(
    copy,
    KernelAbstractions.CPU(),
    () -> 1,
    () -> nothing,
    true,
)

# Minimal array wrapper to exercise backend inference from device arrays
struct FakeGPUArray{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
end
Base.size(A::FakeGPUArray) = size(A.data)
Base.IndexStyle(::Type{<:FakeGPUArray}) = IndexLinear()
Base.getindex(A::FakeGPUArray, i::Int) = A.data[i]
Canapes.backend_from_array(::Type{<:FakeGPUArray}) = TEST_CPU_BACKEND

@testset "GPU API is defined" begin
    @test isdefined(Canapes, :fit_gpu!)
    @test isdefined(Canapes, :recommend_gpu)
    @test isdefined(Canapes, :score_gpu)
end

# ── Shared backend test suite (run on CPU reference + real GPU backends) ──

function _run_gpu_backend_tests(backend; label::String=string(backend))
    @testset "GPU fit parity vs CPU ($label)" begin
        rng = MersenneTwister(42)
        X = sprand(rng, 100, 80, 0.05)

        # ShallowAutoencoder
        me = ShallowAutoencoder(λ=100.0, verbose=false)
        fit_gpu!(me, X; backend=backend)
        mec = ShallowAutoencoder(λ=100.0, verbose=false)
        fit!(mec, X)
        @test me.B ≈ mec.B atol=1e-4

        # CachedALS
        mi = CachedALS(rank=8, max_iter=5, α=10.0, verbose=false)
        fit_gpu!(mi, X; rng=MersenneTwister(1), backend=backend)
        mic = CachedALS(rank=8, max_iter=5, α=10.0, verbose=false)
        fit!(mic, X; rng=MersenneTwister(1))
        @test mi.user_factors ≈ mic.user_factors atol=1e-4
        @test mi.item_factors ≈ mic.item_factors atol=1e-4
        @test mi.user_factors' * mi.item_factors ≈
              mic.user_factors' * mic.item_factors atol=1e-4

        # WeightedMF Cholesky
        mw = WeightedMF(rank=8, max_iter=5, solver=CholeskySolver(), verbose=false)
        fit_gpu!(mw, X; rng=MersenneTwister(1), backend=backend)
        mwc = WeightedMF(rank=8, max_iter=5, solver=CholeskySolver(), verbose=false)
        fit!(mwc, X; rng=MersenneTwister(1))
        @test mw.user_factors ≈ mwc.user_factors atol=1e-4
        @test mw.item_factors ≈ mwc.item_factors atol=1e-4
        @test mw.user_factors' * mw.item_factors ≈
              mwc.user_factors' * mwc.item_factors atol=1e-4

        # WeightedMF NonNegativeSolver
        mn = WeightedMF(rank=4, max_iter=5, solver=NonNegativeSolver(), verbose=false)
        fit_gpu!(mn, X; rng=MersenneTwister(2), backend=backend)
        mnc = WeightedMF(rank=4, max_iter=5, solver=NonNegativeSolver(), verbose=false)
        fit!(mnc, X; rng=MersenneTwister(2))
        @test mn.user_factors ≈ mnc.user_factors atol=1e-4
        @test mn.item_factors ≈ mnc.item_factors atol=1e-4
    end

    @testset "GPU input contracts ($label)" begin
        rng = MersenneTwister(42)
        X = sprand(rng, 50, 30, 0.1)
        X_bad = copy(X)
        nonzeros(X_bad)[1] = NaN

        # Unfitted models are rejected by scoring paths
        m_uf = CachedALS(rank=4, max_iter=3, verbose=false)
        @test_throws ArgumentError score_gpu(m_uf, X; backend=backend)
        @test_throws ArgumentError recommend_gpu(m_uf, X; backend=backend)

        # NaN and empty inputs are rejected by fit_gpu! and leave the model
        # unfitted (transactional)
        for m in (ShallowAutoencoder(λ=100.0, verbose=false),
                  CachedALS(rank=4, max_iter=1, verbose=false),
                  WeightedMF(rank=4, max_iter=1, verbose=false))
            @test_throws ArgumentError fit_gpu!(m, X_bad; backend=backend)
            @test !m.is_fitted
            @test_throws ArgumentError fit_gpu!(m, spzeros(0, 0); backend=backend)
            @test !m.is_fitted
        end

        # A failed GPU refit keeps the previously fitted state intact
        m = WeightedMF(rank=4, max_iter=2, verbose=false)
        fit!(m, X; rng=MersenneTwister(1))
        U_before = copy(m.user_factors)
        @test_throws ArgumentError fit_gpu!(m, X_bad; backend=backend)
        @test m.is_fitted
        @test m.user_factors == U_before

        # Unsupported solvers and feedback fail loudly
        @test_throws ArgumentError fit_gpu!(
            CachedALS(rank=4, solver=CGSolver(), max_iter=1, verbose=false), X; backend=backend)
        @test_throws ArgumentError fit_gpu!(
            WeightedMF(rank=4, solver=CGSolver(), max_iter=1, verbose=false), X; backend=backend)
        @test_throws ArgumentError fit_gpu!(
            WeightedMF(rank=4, max_iter=1, feedback=Explicit, verbose=false), X; backend=backend)

        # Unknown backend name
        @test_throws ArgumentError fit_gpu!(
            ShallowAutoencoder(λ=100.0, verbose=false), X; backend=:bogus)

        # Dimension mismatch on a fitted model
        m = CachedALS(rank=4, max_iter=2, verbose=false)
        fit!(m, X; rng=MersenneTwister(1))
        X_wide = sprand(rng, 50, 40, 0.1)
        @test_throws DimensionMismatch score_gpu(m, X_wide; backend=backend)
        @test_throws DimensionMismatch recommend_gpu(m, X_wide; backend=backend)

        # k clamps to n_items
        @test size(recommend_gpu(m, X; k=1000, backend=backend)) == (50, 30)
    end

    @testset "GPU score and recommend ($label)" begin
        rng = MersenneTwister(42)
        X = sprand(rng, 30, 20, 0.1)
        model = CachedALS(rank=4, max_iter=3, verbose=false)
        fit!(model, X; rng=MersenneTwister(1))

        scores_gpu = score_gpu(model, X; backend=backend)
        scores_cpu = model.user_factors' * model.item_factors
        @test size(scores_gpu) == size(scores_cpu)
        @test scores_gpu ≈ scores_cpu atol=1e-5

        preds = recommend_gpu(model, X; k=5, batch_size=7, backend=backend)
        @test size(preds) == (30, 5)
        @test all(p -> 1 <= p <= 20, preds)
        @test preds == recommend(model, X; k=5)
    end
end

# ── Always-run: generic layer on the CPU reference backend ──

@testset "Generic GPU layer (CPU reference backend)" begin
    _run_gpu_backend_tests(TEST_CPU_BACKEND; label="CPU reference")
end

@testset "No-solver backend falls back to CPU solve" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 50, 30, 0.1)
    m = ShallowAutoencoder(λ=100.0, verbose=false)
    fit_gpu!(m, X; backend=NO_SOLVER_BACKEND)
    mc = ShallowAutoencoder(λ=100.0, verbose=false)
    fit!(mc, X)
    @test m.is_fitted
    @test m.B ≈ mc.B atol=1e-4
end

@testset "Memory guard falls back to CPU fit" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 50, 30, 0.1)
    m = ShallowAutoencoder(λ=100.0, verbose=false)
    @test_logs (:warn, r"Insufficient GPU memory") fit_gpu!(m, X; backend=TINY_MEMORY_BACKEND)
    mc = ShallowAutoencoder(λ=100.0, verbose=false)
    fit!(mc, X)
    @test m.is_fitted
    @test m.B ≈ mc.B atol=1e-4
end

@testset "Backend inference from device arrays + conflict" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 20, 15, 0.2)
    model = CachedALS(rank=4, max_iter=2, verbose=false)
    fit!(model, X; rng=MersenneTwister(1))
    Xg = FakeGPUArray(Matrix(X))
    expected = model.user_factors' * model.item_factors

    # device-array input infers the backend when backend=nothing (wins over
    # the loaded-extension scan)
    @test score_gpu(model, Xg) ≈ expected atol=1e-5
    # matching explicit backend is accepted
    @test score_gpu(model, Xg; backend=TEST_CPU_BACKEND) ≈ expected atol=1e-5
    # conflicting explicit backend is an error
    @test_throws ArgumentError score_gpu(model, Xg; backend=NO_SOLVER_BACKEND)
    # CPU input with an explicit backend works
    @test score_gpu(model, X; backend=TEST_CPU_BACKEND) ≈ expected atol=1e-5
end

@testset "Sparse upload consolidates duplicate CSC entries" begin
    # non-canonical CSC: duplicate stored entry at (1, 1) with values 1.0 + 2.0
    Xdup = SparseMatrixCSC(3, 3, [1, 3, 4, 5], [1, 1, 2, 3], [1.0, 2.0, 1.0, 1.0])
    @test !Canapes._is_canonical_csc(Xdup)
    Xc = Canapes._canonical_csc(Xdup)
    @test Canapes._is_canonical_csc(Xc)
    m = ShallowAutoencoder(λ=10.0, verbose=false)
    fit_gpu!(m, Xdup; backend=TEST_CPU_BACKEND)
    mc = ShallowAutoencoder(λ=10.0, verbose=false)
    fit!(mc, Xc)
    @test m.B ≈ mc.B atol=1e-4
end

# ── Real GPU backends (only run when a functional device is available) ──

const HAS_CUDA = try
    import CUDA   # `import` (not `using`): loading CUDA triggers the package
    CUDA.functional()   # extension without importing CUDA's exports into Main
catch
    false
end

if HAS_CUDA
    @testset "CUDA backend" begin
        _run_gpu_backend_tests(nothing; label="CUDA (auto-detected)")
    end
end

const HAS_AMDGPU = try
    import AMDGPU
    AMDGPU.functional()
catch
    false
end

if HAS_AMDGPU
    @testset "AMDGPU backend" begin
        _run_gpu_backend_tests(nothing; label="AMDGPU (auto-detected)")
    end
end
