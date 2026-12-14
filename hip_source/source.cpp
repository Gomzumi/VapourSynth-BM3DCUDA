/*
 * AviSynth+ wrapper for BM3DHIP
 * Port of VapourSynth-BM3DHIP's bm3dhip (Copyright (c) 2021 WolframRhodium)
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

#include <hip/hip_runtime.h>

#include "../common/avs_common.hpp"

using namespace std::string_literals;
using namespace bm3d_avs;

extern hipGraphExec_t get_graphexec(
    float * d_res, float * d_src, float * h_res,
    int width, int height, int stride,
    float sigma, int block_step, int bm_range,
    int radius, int ps_num, int ps_range,
    bool chroma, float sigma_u, float sigma_v,
    bool final_, float extractor
) noexcept;


namespace {

#define checkError(expr) do {                                            \
    if (hipError_t result = expr; result != hipSuccess) [[unlikely]] { \
        const char * error_str = hipGetErrorString(result);             \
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

struct HIP_Resource {
    Resource<float *, hipFree> d_src;
    Resource<float *, hipFree> d_res;
    Resource<float *, hipHostFree> h_res;
    Resource<hipStream_t, hipStreamDestroy> stream;
    std::array<Resource<hipGraphExec_t, hipGraphExecDestroy>, 3> graphexecs;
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
    checkError(hipGetDeviceCount(&device_count));
    if (o.device_id < 0 || o.device_id >= device_count) {
        set_error("invalid device ID (" + std::to_string(o.device_id) + ")");
    }
    checkError(hipSetDevice(o.device_id));
    return o;
}

// ---------------------------------------------------------------------------
// BM3D_HIP
// ---------------------------------------------------------------------------

class BM3DHIP : public GenericVideoFilter {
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
    std::vector<HIP_Resource> resources_;
    std::mutex resources_lock_;

    struct Lease {
        BM3DHIP * owner;
        HIP_Resource resource;

        static HIP_Resource take(BM3DHIP * o) {
            o->semaphore_.acquire();
            std::lock_guard lock { o->resources_lock_ };
            HIP_Resource r = std::move(o->resources_.back());
            o->resources_.pop_back();
            return r;
        }

        explicit Lease(BM3DHIP * o) : owner(o), resource(take(o)) {}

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
    BM3DHIP(const AVSValue & args, IScriptEnvironment * env)
        : GenericVideoFilter(args[ARG_CLIP].AsClip()),
          ref_(args[ARG_REF].Defined() ? args[ARG_REF].AsClip() : nullptr),
          p_(parse_common(args, "BM3D_HIP", env)),
          layout_(plane_layout(vi)),
          src_vi_(vi),
          v8_(has_interface_v8(env))
    {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3D_HIP: %s", message.c_str());
        };

        const GpuOptions gpu = parse_gpu(args, "BM3D_HIP", env);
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
            Resource<float *, hipFree> d_src {};
            if (i == 0) {
                checkError(hipMallocPitch(
                    reinterpret_cast<void **>(&d_src.data), &d_pitch, max_width * sizeof(float), source_rows));
                if (d_pitch > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    set_error("device pitch exceeds the supported range");
                }
                d_stride = static_cast<int>(d_pitch / sizeof(float));
                d_pitch_ = static_cast<int>(d_pitch);
            } else {
                checkError(hipMalloc(reinterpret_cast<void **>(&d_src.data), source_rows * d_pitch));
            }

            Resource<float *, hipFree> d_res {};
            checkError(hipMalloc(reinterpret_cast<void **>(&d_res.data), result_rows * d_pitch));

            Resource<float *, hipHostFree> h_res {};
            checkError(hipHostMalloc(reinterpret_cast<void **>(&h_res.data),
                buffer_rows * d_pitch, hipHostMallocNonCoherent));

            Resource<hipStream_t, hipStreamDestroy> stream {};
            checkError(hipStreamCreateWithFlags(&stream.data, hipStreamNonBlocking));

            std::array<Resource<hipGraphExec_t, hipGraphExecDestroy>, 3> graphexecs {};
            if (chroma) {
                graphexecs[0] = get_graphexec(
                    d_res, d_src, h_res,
                    width, height, d_stride,
                    sigma[0], p_.block_step[0], p_.bm_range[0],
                    radius, p_.ps_num[0], p_.ps_range[0],
                    true, sigma[1], sigma[2], final_, gpu.extractor);
                if (!graphexecs[0]) {
                    set_error("failed to create the HIP graph");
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
                            set_error("failed to create the HIP graph");
                        }
                    }
                }
            }

            resources_.push_back(HIP_Resource{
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
        vi = bm3d_output_vi(vi, radius, "BM3D_HIP", env);
    }

    ~BM3DHIP() override {
        hipSetDevice(device_id_);
        resources_.clear();
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3D_HIP: %s", message.c_str());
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

        if (auto error = hipSetDevice(device_id_); error != hipSuccess) {
            set_error(hipGetErrorString(error));
        }

        Lease lease { this };
        HIP_Resource & resource = lease.resource;

        float * const h_res = resource.h_res;
        hipStream_t stream = resource.stream;
        const int d_pitch = d_pitch_;
        const int d_stride = d_pitch / static_cast<int>(sizeof(float));

        if (p_.chroma) {
            const int width = src->GetRowSize(PLANAR_Y) / static_cast<int>(sizeof(float));
            const int height = src->GetHeight(PLANAR_Y);
            const int width_bytes = width * static_cast<int>(sizeof(float));

            hipGraphExec_t graphexec = resource.graphexecs[0];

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

            checkError(hipGraphLaunch(graphexec, stream));
            checkError(hipStreamSynchronize(stream));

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

                hipGraphExec_t graphexec = resource.graphexecs[i];

                float * h_src = h_res;
                for (int k = 0; k < num_input_frames; ++k) {
                    bitblt(
                        h_src, d_pitch,
                        srcs[k]->GetReadPtr(plane), srcs[k]->GetPitch(plane),
                        width_bytes, height);
                    h_src += static_cast<std::size_t>(d_stride) * height;
                }

                checkError(hipGraphLaunch(graphexec, stream));
                checkError(hipStreamSynchronize(stream));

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
// Plugin interface
// ---------------------------------------------------------------------------

const std::string kBM3DArgs = std::string(kCommonArgs) + kGpuArgs;
const std::string kBM3Dv2Args = kBM3DArgs;

AVSValue __cdecl CreateBM3D(AVSValue args, void *, IScriptEnvironment * env) {
    return new BM3DHIP(args, env);
}

AVSValue __cdecl CreateBM3Dv2(AVSValue args, void *, IScriptEnvironment * env) {
    std::vector<int> planes;
    if (auto skip = v2_prepare(args, planes, "BM3Dv2_HIP", env)) {
        return *skip;
    }

    return v2_compose(args, ARG_GPU_COUNT, kArgNames, "BM3D_HIP", planes, env);
}

} // namespace

const AVS_Linkage * AVS_linkage = nullptr;

extern "C" AVS_PLUGIN_EXPORT const char * __stdcall AvisynthPluginInit3(
    IScriptEnvironment * env, const AVS_Linkage * const vectors
) {
    AVS_linkage = vectors;

    env->AddFunction("BM3D_HIP", kBM3DArgs.c_str(), CreateBM3D, nullptr);
    env->AddFunction("BM3Dv2_HIP", kBM3Dv2Args.c_str(), CreateBM3Dv2, nullptr);
    env->AddFunction("BM3D_VAggregate", kVAggregateArgs, CreateVAggregate, nullptr);

    return "BM3D algorithm implemented in HIP (AMD)";
}
