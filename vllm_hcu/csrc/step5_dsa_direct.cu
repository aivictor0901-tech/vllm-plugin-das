// SPDX-License-Identifier: Apache-2.0
//
// Compile beside the matching FlashAttention sparse-region source so this
// launcher can reuse its native FP8 tile and validated tensor interface.

#include "sparse_region_attention_fp8.cu"

std::vector<at::Tensor> step5_dsa_prefill_direct(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &packed, const at::Tensor &counts, int64_t groups,
    int64_t region, c10::optional<double> scale, double k_scale, double v_scale) {
    using namespace sparse_region_detail;
    auto launch = [](RegionArgs args, dim3 grid, hipStream_t stream, int parts, int dim) {
        TORCH_CHECK(parts == 1 && dim == 192 && args.region == 8 && args.heads_per_group == 16
                    && region_fp8_offset32_fits(args), "Step5 DSA direct requires R8/G16 and 32-bit offsets");
        constexpr int options = kFp8Opt | kFp8EarlyV | kFp8NativeMmac |
                                kFp8UniformRegions | kFp8PermuteNativeV;
        sparse_region_attention_kernel<false, false, true, true, options>
            <<<grid, 64, 0, stream>>>(args);
    };
    return run_region_attention<true>(q, k, v, packed, counts, c10::nullopt, groups, region,
        scale, k_scale, v_scale, launch, region_default_parts);
}
