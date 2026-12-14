/*
 * AviSynth+ wrapper for BM3DCUDA
 * Port of VapourSynth-BM3DCUDA's bm3dcuda (Copyright (c) 2021 WolframRhodium)
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
 *
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <cuda_runtime.h>

#include "../common/avs_common.hpp"

using namespace std::string_literals;
using namespace bm3d_avs;

extern cudaGraphExec_t get_graphexec(
    float * d_res, float * d_src, float * h_res,
    int width, int height, int stride,
    float sigma, int block_step, int bm_range,
    int radius, int ps_num, int ps_range,
    bool chroma, float sigma_u, float sigma_v,
    bool final_, float extractor
) noexcept;

extern std::variant<cudaGraphExec_t, std::string> get_rolling_graphexec(
    float * d_accum, float * d_scratch, float * d_src,
    float * h_src, float * h_output,
    int * d_params, int * h_params,
    int width, int height, int stride,
    const float sigma[3], const int block_step[3],
    const int bm_range[3], const int ps_num[3], const int ps_range[3],
    int radius, int chunk_size, int process_mask, int video_planes,
    int subsampling_w, int subsampling_h,
    bool chroma, bool final_, float extractor
);

namespace {

#define checkError(expr) do {                                            \
    if (cudaError_t result = expr; result != cudaSuccess) [[unlikely]] { \
        const char * error_str = cudaGetErrorString(result);             \
        set_error("'"s + # expr + "' failed: " + error_str);             \
    }                                                                    \
} while(0)

constexpr int kFast = 4;

struct ticket_semaphore {
    std::atomic<intptr_t> ticket {};
    std::atomic<intptr_t> current {};

    void acquire() noexcept {
        intptr_t tk { ticket.fetch_add(1, std::memory_order::acquire) };
        while (true) {
            intptr_t curr { current.load(std::memory_order::acquire) };
            if (tk <= curr) {
                return;
            }
            current.wait(curr, std::memory_order::relaxed);
        }
    }

    void release() noexcept {
        current.fetch_add(1, std::memory_order::release);
        current.notify_all();
    }
};

template <typename T, auto deleter>
    requires
        std::default_initializable<T> &&
        std::is_trivially_copy_assignable_v<T> &&
        std::convertible_to<T, bool> &&
        std::invocable<decltype(deleter), T>
struct Resource {
    T data {};

    [[nodiscard]] constexpr Resource() noexcept = default;

    [[nodiscard]] constexpr Resource(T x) noexcept : data(x) {}

    [[nodiscard]] constexpr Resource(Resource&& other) noexcept
        : data(std::exchange(other.data, T{}))
    { }

    constexpr Resource& operator=(Resource&& other) noexcept {
        if (this == &other) return *this;
        deleter_(data);
        data = std::exchange(other.data, T{});
        return *this;
    }

    Resource operator=(Resource other) = delete;

    Resource(const Resource& other) = delete;

    constexpr operator T() const noexcept {
        return data;
    }

    constexpr auto deleter_(T x) noexcept {
        if (x) {
            deleter(x);
        }
    }

    constexpr Resource& operator=(T x) noexcept {
        deleter_(data);
        data = x;
        return *this;
    }

    constexpr ~Resource() noexcept {
        deleter_(data);
    }
};

struct CUDA_Resource {
    Resource<float *, cudaFree> d_src;
    Resource<float *, cudaFree> d_res;
    Resource<float *, cudaFreeHost> h_res;
    Resource<cudaStream_t, cudaStreamDestroy> stream;
    std::array<Resource<cudaGraphExec_t, cudaGraphExecDestroy>, 3> graphexecs;
};

inline void Aggregation(
    float * AVS_RESTRICT dstp, int dst_stride,
    const float * AVS_RESTRICT srcp, int src_stride,
    int width, int height
) noexcept {
    const float * wdst = srcp;
    const float * weight = &srcp[static_cast<std::size_t>(height) * src_stride];
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            dstp[x] = wdst[x] / weight[x];
        }
        dstp += dst_stride;
        wdst += src_stride;
        weight += src_stride;
    }
}

struct GpuOptions {
    int device_id;
    bool fast;
    float extractor;
};

GpuOptions parse_gpu(const AVSValue & args, const char * prefix, IScriptEnvironment * env) {
    GpuOptions o;
    o.device_id = args[ARG_DEVICE_ID].AsInt(0);
    o.fast = args[ARG_FAST].AsBool(true);
    const int exponent = args[ARG_EXTRACTOR_EXP].AsInt(0);
    o.extractor = exponent ? std::ldexp(1.0f, exponent) : 0.0f;

    const auto set_error = [&](const std::string & message) {
        env->ThrowError("%s: %s", prefix, message.c_str());
    };
    int device_count;
    checkError(cudaGetDeviceCount(&device_count));
    if (o.device_id < 0 || o.device_id >= device_count) {
        set_error("invalid device ID (" + std::to_string(o.device_id) + ")");
    }
    checkError(cudaSetDevice(o.device_id));
    return o;
}

// ---------------------------------------------------------------------------
// BM3D_CUDA
// ---------------------------------------------------------------------------

class BM3DCUDA : public GenericVideoFilter {
    PClip ref_;
    Params p_;
    PlaneLayout layout_;
    VideoInfo src_vi_;
    bool v8_;

    // stored in graphexec: sigma, block_step, bm_range, ps_num, ps_range, extractor
    int num_copy_engines_ {};
    int d_pitch_ {};
    int device_id_ {};

    ticket_semaphore semaphore_;
    std::vector<CUDA_Resource> resources_;
    std::mutex resources_lock_;

    struct Lease {
        BM3DCUDA * owner;
        CUDA_Resource resource;

        static CUDA_Resource take(BM3DCUDA * o) {
            o->semaphore_.acquire();
            std::lock_guard lock { o->resources_lock_ };
            CUDA_Resource r = std::move(o->resources_.back());
            o->resources_.pop_back();
            return r;
        }

        explicit Lease(BM3DCUDA * o) : owner(o), resource(take(o)) {}

        Lease(const Lease &) = delete;
        Lease & operator=(const Lease &) = delete;

        ~Lease() {
            {
                std::lock_guard lock { owner->resources_lock_ };
                owner->resources_.push_back(std::move(resource));
            }
            owner->semaphore_.release();
        }
    };

public:
    BM3DCUDA(const AVSValue & args, IScriptEnvironment * env)
        : GenericVideoFilter(args[ARG_CLIP].AsClip()),
          ref_(args[ARG_REF].Defined() ? args[ARG_REF].AsClip() : nullptr),
          p_(parse_common(args, "BM3D_CUDA", env)),
          layout_(plane_layout(vi)),
          src_vi_(vi),
          v8_(has_interface_v8(env))
    {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3D_CUDA: %s", message.c_str());
        };

        const GpuOptions gpu = parse_gpu(args, "BM3D_CUDA", env);
        device_id_ = gpu.device_id;
        num_copy_engines_ = gpu.fast ? kFast : 1;

        const int width = src_vi_.width;
        const int height = src_vi_.height;
        const int radius = p_.radius;
        const bool final_ = p_.final_;
        const bool chroma = p_.chroma;

        float sigma[3];
        for (int i = 0; i < 3; ++i) {
            sigma[i] = p_.scaled_sigma(i);
        }

        // GPU resource allocation
        semaphore_.current.store(num_copy_engines_ - 1, std::memory_order::relaxed);
        resources_.reserve(num_copy_engines_);

        const int max_width { p_.process[0] || layout_.count == 1 ? width : plane_width(src_vi_, 1, layout_) };
        const int max_height { p_.process[0] || layout_.count == 1 ? height : plane_height(src_vi_, 1, layout_) };

        const int num_planes { chroma ? 3 : 1 };
        const int temporal_width = 2 * radius + 1;
        const std::size_t source_rows = static_cast<std::size_t>(final_ ? 2 : 1) *
            static_cast<std::size_t>(num_planes) * temporal_width * max_height;
        const std::size_t result_rows = static_cast<std::size_t>(num_planes) *
            temporal_width * 2 * max_height;
        const std::size_t buffer_rows = std::max(source_rows, result_rows);
        std::size_t d_pitch {};
        int d_stride {};
        for (int i = 0; i < num_copy_engines_; ++i) {
            Resource<float *, cudaFree> d_src {};
            if (i == 0) {
                checkError(cudaMallocPitch(
                    &d_src.data, &d_pitch, max_width * sizeof(float), source_rows));
                if (d_pitch > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    set_error("device pitch exceeds the supported range");
                }
                d_stride = static_cast<int>(d_pitch / sizeof(float));
                d_pitch_ = static_cast<int>(d_pitch);
            } else {
                checkError(cudaMalloc(&d_src.data, source_rows * d_pitch));
            }

            Resource<float *, cudaFree> d_res {};
            checkError(cudaMalloc(&d_res.data, result_rows * d_pitch));

            Resource<float *, cudaFreeHost> h_res {};
            checkError(cudaMallocHost(&h_res.data, buffer_rows * d_pitch));

            Resource<cudaStream_t, cudaStreamDestroy> stream {};
            checkError(cudaStreamCreateWithFlags(&stream.data, cudaStreamNonBlocking));

            std::array<Resource<cudaGraphExec_t, cudaGraphExecDestroy>, 3> graphexecs {};
            if (chroma) {
                graphexecs[0] = get_graphexec(
                    d_res, d_src, h_res,
                    width, height, d_stride,
                    sigma[0], p_.block_step[0], p_.bm_range[0],
                    radius, p_.ps_num[0], p_.ps_range[0],
                    true, sigma[1], sigma[2], final_, gpu.extractor);
                if (!graphexecs[0]) {
                    set_error("failed to create the CUDA graph");
                }
            } else {
                for (int plane = 0; plane < layout_.count; ++plane) {
                    if (p_.process[plane]) {
                        graphexecs[plane] = get_graphexec(
                            d_res, d_src, h_res,
                            plane_width(src_vi_, plane, layout_),
                            plane_height(src_vi_, plane, layout_), d_stride,
                            sigma[plane], p_.block_step[plane], p_.bm_range[plane],
                            radius, p_.ps_num[plane], p_.ps_range[plane],
                            false, 0.0f, 0.0f, final_, gpu.extractor);
                        if (!graphexecs[plane]) {
                            set_error("failed to create the CUDA graph");
                        }
                    }
                }
            }

            resources_.push_back(CUDA_Resource{
                .d_src = std::move(d_src),
                .d_res = std::move(d_res),
                .h_res = std::move(h_res),
                .stream = std::move(stream),
                .graphexecs = std::move(graphexecs)
            });
        }

        if (radius) {
            child->SetCacheHints(CACHE_WINDOW, temporal_width);
            if (ref_) {
                ref_->SetCacheHints(CACHE_WINDOW, temporal_width);
            }
        }
        vi = bm3d_output_vi(vi, radius, "BM3D_CUDA", env);
    }

    ~BM3DCUDA() override {
        cudaSetDevice(device_id_);
        resources_.clear();
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3D_CUDA: %s", message.c_str());
        };

        const int radius = p_.radius;
        const int temporal_width = 2 * radius + 1;
        const bool final_ = p_.final_;
        const int num_input_frames = temporal_width * (final_ ? 2 : 1); // including ref
        const int num_frames = src_vi_.num_frames;

        std::vector<PVideoFrame> srcs;
        srcs.reserve(num_input_frames);
        if (final_) {
            for (int i = -radius; i <= radius; ++i) {
                srcs.emplace_back(ref_->GetFrame(std::clamp(n + i, 0, num_frames - 1), env));
            }
        }
        for (int i = -radius; i <= radius; ++i) {
            srcs.emplace_back(child->GetFrame(std::clamp(n + i, 0, num_frames - 1), env));
        }
        const PVideoFrame & src = srcs[radius + (final_ ? temporal_width : 0)];

        PVideoFrame dst = make_bm3d_dst(
            vi, src, layout_, p_.process, radius, p_.zero_init, v8_, env);

        if (auto error = cudaSetDevice(device_id_); error != cudaSuccess) {
            set_error(cudaGetErrorString(error));
        }

        Lease lease { this };
        CUDA_Resource & resource = lease.resource;

        float * const h_res = resource.h_res;
        cudaStream_t stream = resource.stream;
        const int d_pitch = d_pitch_;
        const int d_stride = d_pitch / static_cast<int>(sizeof(float));

        if (p_.chroma) {
            const int width = src->GetRowSize(PLANAR_Y) / static_cast<int>(sizeof(float));
            const int height = src->GetHeight(PLANAR_Y);
            const int width_bytes = width * static_cast<int>(sizeof(float));

            cudaGraphExec_t graphexec = resource.graphexecs[0];

            float * h_src = h_res;
            for (int outer = 0; outer < (final_ ? 2 : 1); ++outer) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < temporal_width; ++j) {
                        if (i == 0 || p_.process[i]) {
                            const PVideoFrame & current_src = srcs[j + outer * temporal_width];
                            const int plane = layout_.ids[i];
                            bitblt(
                                h_src, d_pitch,
                                current_src->GetReadPtr(plane), current_src->GetPitch(plane),
                                width_bytes, height);
                        }
                        h_src += static_cast<std::size_t>(d_stride) * height;
                    }
                }
            }

            checkError(cudaGraphLaunch(graphexec, stream));
            checkError(cudaStreamSynchronize(stream));

            float * h_dst = h_res;
            for (int i = 0; i < 3; ++i) {
                if (!p_.process[i]) {
                    h_dst += static_cast<std::size_t>(d_stride) * height * 2 * temporal_width;
                    continue;
                }

                const int plane = layout_.ids[i];
                auto dstp = reinterpret_cast<float *>(dst->GetWritePtr(plane));
                const int dst_pitch = dst->GetPitch(plane);

                if (radius) {
                    bitblt(dstp, dst_pitch, h_dst, d_pitch, width_bytes, height * 2 * temporal_width);
                } else {
                    Aggregation(dstp, dst_pitch / static_cast<int>(sizeof(float)),
                        h_dst, d_stride, width, height);
                }

                h_dst += static_cast<std::size_t>(d_stride) * height * 2 * temporal_width;
            }
        } else {
            for (int i = 0; i < layout_.count; ++i) {
                if (!p_.process[i]) {
                    continue;
                }
                const int plane = layout_.ids[i];

                const int width = src->GetRowSize(plane) / static_cast<int>(sizeof(float));
                const int height = src->GetHeight(plane);
                const int width_bytes = width * static_cast<int>(sizeof(float));

                cudaGraphExec_t graphexec = resource.graphexecs[i];

                float * h_src = h_res;
                for (int k = 0; k < num_input_frames; ++k) {
                    bitblt(
                        h_src, d_pitch,
                        srcs[k]->GetReadPtr(plane), srcs[k]->GetPitch(plane),
                        width_bytes, height);
                    h_src += static_cast<std::size_t>(d_stride) * height;
                }

                checkError(cudaGraphLaunch(graphexec, stream));
                checkError(cudaStreamSynchronize(stream));

                auto dstp = reinterpret_cast<float *>(dst->GetWritePtr(plane));
                const int dst_pitch = dst->GetPitch(plane);

                if (radius) {
                    bitblt(dstp, dst_pitch, h_res, d_pitch, width_bytes, height * 2 * temporal_width);
                } else {
                    Aggregation(dstp, dst_pitch / static_cast<int>(sizeof(float)),
                        h_res, d_stride, width, height);
                }
            }
        }

        if (radius) {
            set_vbm3d_props(dst, radius, p_.process, v8_, env);
        }

        return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int) override {
        return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
};

// ---------------------------------------------------------------------------
// BM3Dv2_CUDA rolling temporal mode
// ---------------------------------------------------------------------------

struct RollingResource {
    Resource<float *, cudaFree> d_src;
    Resource<float *, cudaFree> d_scratch;
    Resource<float *, cudaFree> d_accum;
    Resource<float *, cudaFreeHost> h_src;
    Resource<float *, cudaFreeHost> h_output;
    Resource<int *, cudaFree> d_params;
    Resource<int *, cudaFreeHost> h_params;
    Resource<cudaStream_t, cudaStreamDestroy> stream;
    Resource<cudaGraphExec_t, cudaGraphExecDestroy> graphexec;
};

class RollingCUDA : public GenericVideoFilter {
    PClip ref_;
    Params p_;
    PlaneLayout layout_;
    bool v8_;

    int radius_ {};
    int chunk_size_ {};
    int device_id_ {};
    int d_pitch_ {};

    std::size_t source_rows_ {};
    std::size_t output_rows_ {};
    std::size_t output_plane_rows_[3] {};
    std::size_t output_step_rows_[3] {};
    RollingResource resource_ {};
    std::mutex resource_lock_;
    RollingCache cache_;

public:
    RollingCUDA(const AVSValue & args, const RollingOptions & options, IScriptEnvironment * env)
        : GenericVideoFilter(args[ARG_CLIP].AsClip()),
          ref_(args[ARG_REF].Defined() ? args[ARG_REF].AsClip() : nullptr),
          p_(parse_common(args, "BM3Dv2_CUDA rolling", env)),
          layout_(plane_layout(vi)),
          v8_(has_interface_v8(env))
    {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3Dv2_CUDA rolling: %s", message.c_str());
        };

        cache_.init(options.cache_chunks, options.cache_limit, options.cache_adaptive);

        const int width = vi.width;
        const int height = vi.height;
        const int chunk_size = options.chunk;

        float sigma[3];
        for (int i = 0; i < 3; ++i) {
            sigma[i] = p_.scaled_sigma(i);
        }

        radius_ = p_.radius;
        if (radius_ <= 0) {
            set_error("\"radius\" must be positive");
        }
        if (radius_ > (std::numeric_limits<int>::max() - chunk_size) / 4) {
            set_error("\"radius\" is too large for rolling temporal processing");
        }
        chunk_size_ = chunk_size;

        const GpuOptions gpu = parse_gpu(args, "BM3Dv2_CUDA rolling", env);
        device_id_ = gpu.device_id;

        const int video_planes = layout_.count;
        const int subsampling_w = video_planes > 1 ? vi.GetPlaneWidthSubsampling(layout_.ids[1]) : 0;
        const int subsampling_h = video_planes > 1 ? vi.GetPlaneHeightSubsampling(layout_.ids[1]) : 0;

        int process_mask = 0;
        for (int plane = 0; plane < video_planes; ++plane) {
            process_mask |= static_cast<int>(p_.process[plane]) << plane;
        }

        if (process_mask) {
            const int source_width = chunk_size + 4 * radius_;
            const int temporal_width = 2 * radius_ + 1;
            const int clips = p_.final_ ? 2 : 1;
            const int max_width = p_.process[0] ? width : width >> subsampling_w;
            const int max_height = p_.process[0] ? height : height >> subsampling_h;
            const int graph_planes = p_.chroma ? 3 : 1;
            if (max_width > std::numeric_limits<int>::max() - 255) {
                set_error("clip width exceeds CUDA grid limits");
            }
            if (max_height > 65535) {
                set_error("clip height exceeds CUDA grid limits");
            }

            const std::size_t min_temporal_stride = static_cast<std::size_t>(max_width) * max_height;
            const std::size_t max_source_offset = min_temporal_stride * source_width * graph_planes;
            const std::size_t max_scratch_offset = min_temporal_stride * temporal_width * 2 * graph_planes;
            if (max_source_offset > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                max_scratch_offset > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                set_error("clip dimensions exceed CUDA indexing limits");
            }

            if (p_.chroma) {
                source_rows_ = static_cast<std::size_t>(source_width) * height * clips * 3;
                output_rows_ = static_cast<std::size_t>(chunk_size) * 6 * height;
                for (int plane = 0; plane < 3; ++plane) {
                    output_plane_rows_[plane] = static_cast<std::size_t>(plane) * 2 * height;
                    output_step_rows_[plane] = 6ULL * height;
                }
            } else {
                for (int plane = 0; plane < video_planes; ++plane) {
                    if (!p_.process[plane]) {
                        continue;
                    }
                    const int plane_h = plane ? height >> subsampling_h : height;
                    const std::size_t s_rows = static_cast<std::size_t>(clips) * source_width * plane_h;
                    const std::size_t o_rows = static_cast<std::size_t>(chunk_size) * 2 * plane_h;
                    source_rows_ += s_rows;
                    output_plane_rows_[plane] = output_rows_;
                    output_step_rows_[plane] = 2ULL * plane_h;
                    output_rows_ += o_rows;
                }
            }

            const std::size_t scratch_rows = static_cast<std::size_t>(graph_planes) *
                temporal_width * 2 * max_height;

            std::size_t pitch;
            checkError(cudaMallocPitch(
                &resource_.d_src.data, &pitch,
                static_cast<std::size_t>(max_width) * sizeof(float), source_rows_));
            if (pitch > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                pitch % sizeof(float)) {
                set_error("device pitch exceeds the supported range");
            }
            d_pitch_ = static_cast<int>(pitch);
            const std::size_t d_stride = pitch / sizeof(float);
            const std::size_t temporal_stride = d_stride * max_height;
            const std::size_t source_offset = temporal_stride * source_width * graph_planes;
            const std::size_t scratch_offset = temporal_stride * temporal_width * 2 * graph_planes;
            if (source_offset > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                scratch_offset > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                set_error("device pitch exceeds CUDA indexing limits");
            }

            const std::size_t source_bytes = source_rows_ * pitch;
            const std::size_t scratch_bytes = scratch_rows * pitch;
            const std::size_t output_bytes = output_rows_ * pitch;

            checkError(cudaMalloc(&resource_.d_scratch.data, scratch_bytes));
            checkError(cudaMalloc(&resource_.d_accum.data, output_bytes));
            checkError(cudaMallocHost(&resource_.h_src.data, source_bytes));
            checkError(cudaMallocHost(&resource_.h_output.data, output_bytes));

            const std::size_t params_count = 1 + static_cast<std::size_t>(chunk_size) +
                2 * static_cast<std::size_t>(radius_);
            const std::size_t params_bytes = params_count * sizeof(int);
            checkError(cudaMalloc(&resource_.d_params.data, params_bytes));
            checkError(cudaMallocHost(&resource_.h_params.data, params_bytes));
            checkError(cudaStreamCreateWithFlags(&resource_.stream.data, cudaStreamNonBlocking));

            const auto graph = get_rolling_graphexec(
                resource_.d_accum, resource_.d_scratch,
                resource_.d_src, resource_.h_src, resource_.h_output,
                resource_.d_params, resource_.h_params,
                width, height, static_cast<int>(d_stride),
                sigma, p_.block_step, p_.bm_range, p_.ps_num, p_.ps_range,
                radius_, chunk_size, process_mask,
                video_planes, subsampling_w, subsampling_h,
                p_.chroma, p_.final_, gpu.extractor);
            if (std::holds_alternative<std::string>(graph)) {
                set_error(std::get<std::string>(graph));
            }
            resource_.graphexec = std::get<cudaGraphExec_t>(graph);
        }

        child->SetCacheHints(CACHE_WINDOW, chunk_size + 4 * radius_);
        if (ref_) {
            ref_->SetCacheHints(CACHE_WINDOW, chunk_size + 4 * radius_);
        }
    }

    ~RollingCUDA() override {
        cudaSetDevice(device_id_);
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        if (auto cached = cache_.get(n)) {
            return *cached;
        }

        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3Dv2_CUDA rolling: %s", message.c_str());
        };

        const int64_t chunk_start_64 = static_cast<int64_t>(n / chunk_size_) * chunk_size_;
        const int chunk_start = static_cast<int>(chunk_start_64);
        const int64_t clip_last = static_cast<int64_t>(vi.num_frames) - 1;
        const int valid_outputs = static_cast<int>(std::min<int64_t>(
            chunk_size_, static_cast<int64_t>(vi.num_frames) - chunk_start_64));
        const int64_t logical_first = chunk_start_64 - 2LL * radius_;
        const int logical_source_width = chunk_size_ + 4 * radius_;
        const int centers = chunk_size_ + 2 * radius_;
        const int first_frame = static_cast<int>(std::max<int64_t>(logical_first, 0));
        const int last_frame = static_cast<int>(std::min<int64_t>(
            chunk_start_64 + chunk_size_ - 1 + 2LL * radius_, clip_last));

        std::vector<PVideoFrame> source_frames;
        std::vector<PVideoFrame> reference_frames;
        source_frames.reserve(last_frame - first_frame + 1);
        for (int frame = first_frame; frame <= last_frame; ++frame) {
            source_frames.emplace_back(child->GetFrame(frame, env));
        }
        if (p_.final_) {
            reference_frames.reserve(last_frame - first_frame + 1);
            for (int frame = first_frame; frame <= last_frame; ++frame) {
                reference_frames.emplace_back(ref_->GetFrame(frame, env));
            }
        }

        std::unique_lock resource_guard { resource_lock_ };
        if (auto cached = cache_.get(n)) {
            return *cached;
        }
        cache_.maybe_grow(chunk_start);

        if (cudaError_t result = cudaSetDevice(device_id_); result != cudaSuccess) {
            set_error(cudaGetErrorString(result));
        }

        RollingResource & resource = resource_;
        const int d_stride = d_pitch_ / static_cast<int>(sizeof(float));
        const auto stage_plane = [&](
            float * & h_dst, const std::vector<PVideoFrame> & frames, int plane, int plane_h
        ) {
            const int width_bytes = frames.front()->GetRowSize(plane);
            for (int logical = 0; logical < logical_source_width; ++logical) {
                const int frame = static_cast<int>(std::clamp<int64_t>(
                    logical_first + logical, 0, clip_last));
                const PVideoFrame & source = frames[frame - first_frame];
                bitblt(h_dst, d_pitch_, source->GetReadPtr(plane), source->GetPitch(plane),
                    width_bytes, plane_h);
                h_dst += static_cast<std::size_t>(d_stride) * plane_h;
            }
        };

        if (source_rows_) {
            float * h_dst = resource.h_src;
            if (p_.chroma) {
                if (p_.final_) {
                    for (int plane = 0; plane < 3; ++plane) {
                        stage_plane(h_dst, reference_frames, layout_.ids[plane], vi.height);
                    }
                }
                for (int plane = 0; plane < 3; ++plane) {
                    stage_plane(h_dst, source_frames, layout_.ids[plane], vi.height);
                }
            } else {
                for (int plane = 0; plane < layout_.count; ++plane) {
                    if (!p_.process[plane]) {
                        continue;
                    }
                    const int plane_h = source_frames.front()->GetHeight(layout_.ids[plane]);
                    if (p_.final_) {
                        stage_plane(h_dst, reference_frames, layout_.ids[plane], plane_h);
                    }
                    stage_plane(h_dst, source_frames, layout_.ids[plane], plane_h);
                }
            }

            resource.h_params.data[0] = logical_source_width;
            for (int center = 0; center < centers; ++center) {
                const int64_t frame = std::clamp<int64_t>(
                    chunk_start_64 - radius_ + center, 0, clip_last);
                resource.h_params.data[1 + center] = static_cast<int>(frame - logical_first);
            }

            if (cudaError_t result = cudaGraphLaunch(resource.graphexec, resource.stream);
                result != cudaSuccess) {
                set_error(cudaGetErrorString(result));
            }
            if (cudaError_t result = cudaStreamSynchronize(resource.stream);
                result != cudaSuccess) {
                set_error(cudaGetErrorString(result));
            }
        }

        std::vector<PVideoFrame> new_cache;
        new_cache.reserve(valid_outputs);
        for (int output = 0; output < valid_outputs; ++output) {
            const std::size_t source_index = static_cast<std::size_t>(
                chunk_start_64 + output - first_frame);
            const PVideoFrame & source = source_frames[source_index];
            PVideoFrame destination = new_frame(vi, source, v8_, env);

            for (int plane = 0; plane < layout_.count; ++plane) {
                const int id = layout_.ids[plane];
                if (!p_.process[plane]) {
                    copy_plane(destination, source, id);
                    continue;
                }
                const std::size_t row = output_plane_rows_[plane] +
                    static_cast<std::size_t>(output) * output_step_rows_[plane];
                const float * h_source = resource.h_output.data + row * d_stride;
                bitblt(destination->GetWritePtr(id), destination->GetPitch(id),
                    h_source, d_pitch_, source->GetRowSize(id), source->GetHeight(id));
            }
            if (layout_.has_alpha) {
                copy_plane(destination, source, PLANAR_A);
            }
            new_cache.push_back(destination);
        }

        PVideoFrame result = new_cache[n - chunk_start];
        cache_.insert(chunk_start, std::move(new_cache));
        return result;
    }

    int __stdcall SetCacheHints(int cachehints, int) override {
        return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
};

// ---------------------------------------------------------------------------
// Plugin interface
// ---------------------------------------------------------------------------

const std::string kBM3DArgs = std::string(kCommonArgs) + kGpuArgs;
const std::string kBM3Dv2Args = kBM3DArgs + kRollingArgs;

AVSValue __cdecl CreateBM3D(AVSValue args, void *, IScriptEnvironment * env) {
    return new BM3DCUDA(args, env);
}

AVSValue __cdecl CreateBM3Dv2(AVSValue args, void *, IScriptEnvironment * env) {
    const RollingOptions options = parse_rolling_options(args, ARG_GPU_COUNT, "BM3Dv2_CUDA", env);

    std::vector<int> planes;
    if (auto skip = v2_prepare(args, planes, "BM3Dv2_CUDA", env)) {
        return *skip;
    }

    if (options.rolling) {
        return new RollingCUDA(args, options, env);
    }

    return v2_compose(args, ARG_GPU_COUNT, kArgNames, "BM3D_CUDA", planes, env);
}

} // namespace

const AVS_Linkage * AVS_linkage = nullptr;

extern "C" AVS_PLUGIN_EXPORT const char * __stdcall AvisynthPluginInit3(
    IScriptEnvironment * env, const AVS_Linkage * const vectors
) {
    AVS_linkage = vectors;

    env->AddFunction("BM3D_CUDA", kBM3DArgs.c_str(), CreateBM3D, nullptr);
    env->AddFunction("BM3Dv2_CUDA", kBM3Dv2Args.c_str(), CreateBM3Dv2, nullptr);
    env->AddFunction("BM3D_VAggregate", kVAggregateArgs, CreateVAggregate, nullptr);

    return "BM3D algorithm implemented in CUDA";
}
