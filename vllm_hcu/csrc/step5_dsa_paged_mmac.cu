// SPDX-License-Identifier: Apache-2.0

#include "sparse_region_attention_fp8.cu"

namespace {
using namespace sparse_region_detail;

constexpr int DirectOptions = kFp8Opt | kFp8EarlyV | kFp8NativeMmac |
                              kFp8UniformRegions | kFp8PermuteNativeV;
constexpr int PackedOptions = DirectOptions | kFp8AdaptiveDirect | kFp8MmacWindow | kFp8MappedPages;

// Deduplicate physical pages shared by requests. Missing pages use the direct tile path.
__global__ void make_page_map(const int *table, const int *lengths, int rows, int columns,
                              int row_stride, int physical_capacity, int *map,
                              int *physical_pages, int *count, int capacity) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows * columns) return;
    const int row = i / columns, column = i % columns;
    if (column >= (lengths[row] + 63) / 64) return;
    const int page = table[row * row_stride + column];
    if (page < 0 || page >= physical_capacity || atomicCAS(map + page, -1, -2) != -1) return;
    const int dense_page = atomicAdd(count, 1);
    if (dense_page >= capacity) {
        atomicExch(map + page, -1);
        return;
    }
    physical_pages[dense_page] = page;
    atomicExch(map + page, dense_page);
}

__global__ void expand_compact_regions(const int *physical_pages, const int *count,
                                        int groups, int regions, int *compact_regions) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    const int total = groups * regions;
    if (i >= total) return;
    const int compact = i % regions;
    const int page_count = min(*count, regions / 8);
    if (compact < page_count * 8) {
        const int page = physical_pages[compact / 8];
        compact_regions[i] = page >= 0 ? page * 8 + (compact & 7) : -1;
    } else {
        compact_regions[i] = -1;
    }
}

__global__ void make_region_map(const int *physical_pages, const int *count,
                                int regions, int physical_region_capacity,
                                int *region_map) {
    const int compact = blockDim.x * blockIdx.x + threadIdx.x;
    const int page_count = min(*count, regions / 8);
    if (compact >= page_count * 8) return;
    const int page = physical_pages[compact / 8];
    const int physical_region = page * 8 + (compact & 7);
    if (page >= 0 && physical_region >= 0 &&
        physical_region < physical_region_capacity) {
        region_map[physical_region] = compact;
    }
}

__global__ void write_offsets_and_bounds(int *offsets, int rows, int total,
                                         const int *count, int *bounds, int capacity) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < total) offsets[i] = (i % rows) % 1024;
    if (i == 0) {
        bounds[0] = 0;
        bounds[1] = min(*count, capacity) * 8 - 1;
        bounds[2] = 0;
        bounds[3] = 2;
    }
}

__global__ void stage_scattered_pages(RegionArgs args, const int *bounds, uint8_t *out_k,
                                     uint8_t *out_v, int regions, const int *physical_pages) {
    region_pack_mmac_window(args, bounds, out_k, out_v, regions, physical_pages);
}

__global__ __launch_bounds__(64) void mapped_window_attention(RegionWindowArgs args) {
    region_attention_tile<false, false, true, true, PackedOptions>(args);
}
}

std::vector<at::Tensor> step5_dsa_prefill_paged_mmac(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &packed, const at::Tensor &counts, int64_t groups,
    int64_t region, c10::optional<double> scale, double k_scale, double v_scale,
    const at::Tensor &table, const at::Tensor &lengths, int64_t pages_bound) {
    using namespace sparse_region_detail;
    TORCH_CHECK(q.defined() && k.defined() && v.defined() &&
                packed.defined() && counts.defined() &&
                table.defined() && lengths.defined(),
                "Step5 paged MMAC received undefined tensor: q=", q.defined(),
                " k=", k.defined(), " v=", v.defined(),
                " packed=", packed.defined(), " counts=", counts.defined(),
                " table=", table.defined(), " lengths=", lengths.defined());
    TORCH_CHECK(table.scalar_type() == at::kInt &&
                lengths.scalar_type() == at::kInt,
                "Step5 paged MMAC metadata dtype mismatch: table=",
                table.scalar_type(), " lengths=", lengths.scalar_type());
    TORCH_CHECK(table.is_cuda() && lengths.is_cuda() &&
                table.device() == q.device() && lengths.device() == q.device() &&
                table.scalar_type() == at::kInt && lengths.scalar_type() == at::kInt &&
                table.dim() == 2 && table.stride(1) == 1 && lengths.is_contiguous() &&
                lengths.numel() == table.size(0), "Invalid Step5 sparse prefill page metadata");
    auto launch = [&](RegionArgs args, dim3 grid, hipStream_t stream, int parts, int dim) {
        TORCH_CHECK(parts == 1 && dim == 192 && args.region == 8 && args.heads_per_group == 16
                    && region_fp8_offset32_fits(args), "Step5 DSA direct requires R8/G16 and 32-bit offsets");
        const int rows = args.rows;
        const int physical_capacity = (args.kv_capacity_tokens + 63) / 64;
        const int requests = table.size(0);
        const int columns = table.size(1);
        // Bound staging to 288 MiB across the two K/V buffers.
        // A 262,140-token request uses 4,096 pages. DP8/batch32 can expose
        // four requests on one rank, so the per-call bound must cover 16,384
        // pages. The staging buffers remain bounded by this explicit cap.
        constexpr int max_pages = 16384;
        if (rows < 4096 || args.num_kv_heads != 4 || args.ks1 != 384 || args.vs1 != 384 ||
            args.ks0 != 1536 || args.vs0 != 1536 || requests == 0 || columns == 0 ||
            pages_bound <= 0 || pages_bound > max_pages || requests * columns > max_pages * 8) {
            sparse_region_attention_kernel<false, false, true, true, DirectOptions>
                <<<grid, 64, 0, stream>>>(args);
            return;
        }
        const int regions = pages_bound * 8;
        at::Tensor stage_k, stage_v, page_map, physical_pages, num_pages, bounds, offsets,
        compact_regions, region_map;
        try {
            auto opts = at::TensorOptions().dtype(at::kByte).device(q.device());
            stage_k = at::empty({args.num_kv_heads, regions * 8, 192}, opts);
            stage_v = at::empty_like(stage_k);
            auto integers = opts.dtype(at::kInt);
            page_map = at::empty({physical_capacity}, integers);
            physical_pages = at::empty({pages_bound}, integers);
            num_pages = at::empty({1}, integers);
            bounds = at::empty({4}, integers);
            offsets = at::empty({args.num_kv_heads, rows}, integers);
            compact_regions = at::empty({args.num_kv_heads, regions}, integers);
            // The staged page list is shared by all KV groups.
            const int physical_regions = (args.kv_capacity_tokens + 7) / 8;
            region_map = at::empty({physical_regions}, integers);
        } catch (const c10::OutOfMemoryError &) {
            sparse_region_attention_kernel<false, false, true, true, DirectOptions>
                <<<grid, 64, 0, stream>>>(args);
            return;
        }
        C10_HIP_CHECK(hipMemsetAsync(page_map.data_ptr<int>(), 0xff, physical_capacity * sizeof(int), stream));
        C10_HIP_CHECK(hipMemsetAsync(num_pages.data_ptr<int>(), 0, sizeof(int), stream));
        make_page_map<<<(requests * columns + 255) / 256, 256, 0, stream>>>(
            table.data_ptr<int>(), lengths.data_ptr<int>(), requests, columns,
            table.stride(0), physical_capacity, page_map.data_ptr<int>(),
            physical_pages.data_ptr<int>(), num_pages.data_ptr<int>(), pages_bound);
        expand_compact_regions<<<(args.num_kv_heads * regions + 255) / 256, 256, 0, stream>>>(
            physical_pages.data_ptr<int>(), num_pages.data_ptr<int>(),
            args.num_kv_heads, regions, compact_regions.data_ptr<int>());
        C10_HIP_CHECK(hipMemsetAsync(
            region_map.data_ptr<int>(), 0xff,
            region_map.numel() * sizeof(int), stream));
        make_region_map<<<(regions + 255) / 256, 256, 0, stream>>>(
            physical_pages.data_ptr<int>(), num_pages.data_ptr<int>(),
            regions, region_map.numel(), region_map.data_ptr<int>());
        const int total = rows * args.num_kv_heads;
        write_offsets_and_bounds<<<(total + 255) / 256, 256, 0, stream>>>(
            offsets.data_ptr<int>(), rows, total, num_pages.data_ptr<int>(), bounds.data_ptr<int>(), pages_bound);
        stage_scattered_pages<<<1024, 256, 0, stream>>>(
            args, bounds.data_ptr<int>(), stage_k.data_ptr<uint8_t>(), stage_v.data_ptr<uint8_t>(),
            regions, compact_regions.data_ptr<int>());
        const int physical_regions = (args.kv_capacity_tokens + 7) / 8;
        RegionWindowArgs window{args, bounds.data_ptr<int>(), stage_k.data_ptr<uint8_t>(),
            stage_v.data_ptr<uint8_t>(), regions, offsets.data_ptr<int>(),
            region_map.data_ptr<int>(), 0, nullptr};
        mapped_window_attention<<<grid, 64, 0, stream>>>(window);
    };
    return run_region_attention<true>(q, k, v, packed, counts, c10::nullopt, groups, region,
        scale, k_scale, v_scale, launch, region_default_parts);
}
