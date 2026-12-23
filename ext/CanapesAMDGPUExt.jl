# ──────────────────────────────────────────────────────────────────────────────
# CanapesAMDGPUExt — AMDGPU backend adapter for Canapes.jl GPU support
# ──────────────────────────────────────────────────────────────────────────────
#
# Loaded automatically when AMDGPU.jl is available. The generic GPU layer
# (KernelAbstractions kernels, drivers, memory guards, CPU fallbacks) lives in
# src/gpu.jl and works with any backend; this extension only supplies the
# AMDGPU-specific adapter: array upload, free-memory query, allocator reclaim,
# and dense-solver support.
#
# AMDGPU.jl's rocSOLVER bindings expose LAPACK-style `potrf!`/`potrs!` but do
# not define `LinearAlgebra.cholesky` for `ROCArray`; the driver therefore keeps
# the dense Cholesky inverse on the CPU (`supports_solver = false`) while the
# Gramian GEMM and the portable kernels run on the device.

module CanapesAMDGPUExt

using Canapes
using AMDGPU
using KernelAbstractions

const BACKEND = Canapes._gpu_backend(
    A -> ROCArray(A),
    AMDGPU.ROCBackend(),
    () -> isdefined(AMDGPU, :free) ? AMDGPU.free() : nothing,
    () -> isdefined(AMDGPU, :reclaim) ? AMDGPU.reclaim() : nothing,
    false,  # no LinearAlgebra.cholesky for ROCArray yet
)

Canapes.backend_from_array(::Type{<:ROCArray}) = BACKEND

end # module CanapesAMDGPUExt
