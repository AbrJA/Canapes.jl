# ──────────────────────────────────────────────────────────────────────────────
# CanapesCUDAExt — CUDA backend adapter for Canapes.jl GPU support
# ──────────────────────────────────────────────────────────────────────────────
#
# Loaded automatically when CUDA.jl is available. The generic GPU layer
# (KernelAbstractions kernels, drivers, memory guards, CPU fallbacks) lives in
# src/gpu.jl and works with any backend; this extension only supplies the
# CUDA-specific adapter: array upload, free-memory query, allocator reclaim,
# and dense-solver support (cuSOLVER).

module CanapesCUDAExt

using Canapes
using CUDA
using KernelAbstractions

const BACKEND = Canapes._gpu_backend(
    A -> CuArray(A),
    CUDA.CUDABackend(),
    () -> CUDA.free_memory(),
    () -> CUDA.reclaim(),
    true,  # cuSOLVER cholesky + inv
)

Canapes.backend_from_array(::Type{<:CuArray}) = BACKEND

end # module CanapesCUDAExt
