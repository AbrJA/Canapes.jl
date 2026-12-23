# API Reference

## Package overview

```@docs
Canapes
```

## Core Types & Utilities

```@autodocs
Modules = [Canapes]
Pages = [
	"types.jl",
	"utils.jl",
	"sparse_utils.jl",
]
```

## Namespaced singletons

```@docs
Links
Sampling
```

## Experimental

```@docs
Canapes.Experimental
Canapes.Experimental.ProbabilisticMF
```

## Callbacks

```@autodocs
Modules = [Canapes]
Pages = ["callbacks.jl"]
```

## Cross-Validation & Hyperparameter Search

```@autodocs
Modules = [Canapes]
Pages = ["crossval.jl"]
```

## Serialization

```@autodocs
Modules = [Canapes]
Pages = ["serialization.jl"]
```

## SoftImpute family

```@docs
AbstractSoftALS
```

## GPU acceleration

The `*_gpu` functions run on the backend extension loaded by the vendor package
(`CUDA.jl` or `AMDGPU.jl`); pass `backend = :cuda` or `:amdgpu` to select one
explicitly, or upload an input array to a backend to infer it.

```@docs
fit_gpu!
score_gpu
recommend_gpu
```

## Tables.jl Integration

```@autodocs
Modules = [Canapes]
Pages = ["tables.jl"]
```
