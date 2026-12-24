# test/test_elementwiseals.jl — Tests for element-wise ALS

@testset "ElementwiseALS basics" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 50, 30, 0.1)

    model = ElementwiseALS(rank=8, λ=0.01, unobserved_weight=1.0, max_iter=10, verbose=false)
    fit!(model, X; rng=MersenneTwister(1))

    @test model.is_fitted
    @test size(model.user_factors) == (8, 50)
    @test size(model.item_factors) == (8, 30)
    @test !any(isnan, model.user_factors)
    @test !any(isnan, model.item_factors)
end

@testset "ElementwiseALS predict" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 50, 30, 0.1)

    model = ElementwiseALS(rank=8, λ=0.01, unobserved_weight=1.0, max_iter=5, verbose=false)
    fit!(model, X; rng=MersenneTwister(1))

    preds = recommend(model, X; k=5)
    @test size(preds) == (50, 5)
    @test all(p -> 1 <= p <= 30, preds)

    # score
    scores = score(model, X)
    @test size(scores) == (50, 30)
    @test !any(isnan, scores)
end

@testset "ElementwiseALS update!" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 50, 30, 0.1)

    model = ElementwiseALS(rank=4, λ=0.01, unobserved_weight=1.0, max_iter=3, verbose=false)
    fit!(model, X; rng=MersenneTwister(1))

    # Incremental update
    update!(model, X; n_iters=2)
    @test model.is_fitted
    @test !any(isnan, model.user_factors)
end

@testset "ElementwiseALS popularity weighting" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 50, 30, 0.1)

    model = ElementwiseALS(rank=4, λ=0.01, unobserved_weight=5.0, popularity_exponent=0.75, max_iter=3, verbose=false)
    fit!(model, X; rng=MersenneTwister(1))

    @test length(model.item_weights) == 30
    @test all(w -> w > 0, model.item_weights)
end

@testset "ElementwiseALS warm start" begin
    rng = MersenneTwister(42)
    X = sprand(rng, 30, 20, 0.15)

    U_init = Float32.(randn(rng, 4, 30) .* 0.01)
    V_init = Float32.(randn(rng, 4, 20) .* 0.01)

    model = ElementwiseALS(rank=4, max_iter=3, verbose=false)
    fit!(model, X; U_init=U_init, V_init=V_init, rng=MersenneTwister(2))
    @test model.is_fitted
end

# Independent dense one-iteration reference for He et al. (2016) eALS Eq. (7)
# objective with uniform observed weight w=1 and missing weights
# c_i = c0 * freq_i^α / Σ_j freq_j^α. Coordinate updates are applied in the
# same order as Algorithm 1 without the Gramian-cache reformulation.
function _eals_dense_reference_step(X::SparseMatrixCSC, U::Matrix{Float64},
                                    V::Matrix{Float64}, λ::Float64,
                                    c0::Float64, alpha::Float64)
    n_users, n_items = size(X)
    k = size(U, 1)
    obs = Matrix{Bool}(X .!= 0)
    freq = vec(sum(obs; dims=1))
    pow_freq = alpha == 0 ? ones(n_items) : freq .^ alpha
    c = c0 .* pow_freq ./ sum(pow_freq)
    U = copy(U); V = copy(V)
    for u in 1:n_users
        for f in 1:k
            denom = λ
            numer = 0.0
            for i in 1:n_items
                w = obs[u, i] ? 1.0 : c[i]
                target = obs[u, i] ? 1.0 : 0.0
                pred_no_f = 0.0
                for g in 1:k
                    g == f && continue
                    pred_no_f += U[g, u] * V[g, i]
                end
                denom += w * V[f, i]^2
                numer += w * V[f, i] * (target - pred_no_f)
            end
            U[f, u] = numer / denom
        end
    end
    for i in 1:n_items
        for f in 1:k
            denom = λ
            numer = 0.0
            for u in 1:n_users
                w = obs[u, i] ? 1.0 : c[i]
                target = obs[u, i] ? 1.0 : 0.0
                pred_no_f = 0.0
                for g in 1:k
                    g == f && continue
                    pred_no_f += U[g, u] * V[g, i]
                end
                denom += w * U[f, u]^2
                numer += w * U[f, u] * (target - pred_no_f)
            end
            V[f, i] = numer / denom
        end
    end
    U, V
end

@testset "ElementwiseALS matches paper one-step dense reference" begin
    rng = MersenneTwister(7)
    Xd = rand(rng, 8, 6) .< 0.45
    X = sparse(Xd)
    X = SparseMatrixCSC{Float64,Int}(X)
    rank = 3
    U0 = randn(rng, rank, size(X, 1)) .* 0.2
    V0 = randn(rng, rank, size(X, 2)) .* 0.2
    λ = 0.3
    c0 = 12.0
    α = 0.5
    model = ElementwiseALS(rank=rank, λ=λ, unobserved_weight=c0,
                           popularity_exponent=α, max_iter=1, tol=-1.0,
                           verbose=false, T=Float64)
    fit!(model, X; U_init=U0, V_init=V0, rng=MersenneTwister(1))
    U_ref, V_ref = _eals_dense_reference_step(X, U0, V0, λ, c0, α)
    @test model.user_factors ≈ U_ref atol=1e-10
    @test model.item_factors ≈ V_ref atol=1e-10

    # objective decreases over iterations when starting from the same init
    hist = LossHistoryCallback()
    model2 = ElementwiseALS(rank=rank, λ=λ, unobserved_weight=c0,
                            popularity_exponent=α, max_iter=4, tol=-1.0,
                            verbose=false, T=Float64)
    fit!(model2, X; U_init=U0, V_init=V0, rng=MersenneTwister(1), callbacks=[hist])
    @test length(hist.losses) == 4
    @test all(isfinite, hist.losses)
    @test hist.losses[end] < hist.losses[1]
end

@testset "ElementwiseALS default c0 and input guards" begin
    @test ElementwiseALS().unobserved_weight == Float32(64.0)
    @test_throws ArgumentError ElementwiseALS(unobserved_weight=0.0)
    @test_throws ArgumentError ElementwiseALS(λ=-1.0)
    @test_throws ArgumentError ElementwiseALS(popularity_exponent=-0.1)
end
