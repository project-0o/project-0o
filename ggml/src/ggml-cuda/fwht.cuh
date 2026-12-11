#include "common.cuh"

// Returns whether the Fast Walsh-Hadamard transform could be used.
// signs (optional, 0o): multiply each source row of signs_n elements by signs first (fused GGML_OP_MUL).
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst,
        const float * signs = nullptr, int64_t signs_n = 0);
