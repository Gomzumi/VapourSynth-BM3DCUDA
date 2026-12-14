/*
 * AviSynth+ wrapper for BM3DCUDA_RTC
 * Port of VapourSynth-BM3DCUDA's bm3dcuda_rtc (Copyright (c) 2021 WolframRhodium)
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
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

#include "../common/avs_common.hpp"

#include "rtc_core.hpp"

using namespace bm3d_avs;

namespace {

// Glue-side error check: throws through env->ThrowError (via set_error)
#define throwOnError(expr) do {                                                       \
    if (CUresult result = expr; result != CUDA_SUCCESS) [[unlikely]] {                \
        const char * error_str = nullptr;                                             \
        cuGetErrorString(result, &error_str);                                         \
        set_error("'"s + # expr + "' failed: " + (error_str ? error_str : "unknown")); \
    }                                                                                 \
} while(0)

enum RtcArg : int {
    ARG_BM_ERROR_S = ARG_GPU_COUNT,
    ARG_TRANSFORM_2D_S,
    ARG_TRANSFORM_1D_S,
    ARG_RTC_COUNT
};

constexpr const char * kRtcArgs =
    "[bm_error_s]s*"
    "[transform_2d_s]s*"
    "[transform_1d_s]s*";

constexpr const char * kRtcArgNames[] {
    nullptr, "ref", "sigma", "block_step", "bm_range", "radius",
    "ps_num", "ps_range", "chroma", "zero_init",
    "device_id", "fast", "extractor_exp",
    "bm_error_s", "transform_2d_s", "transform_1d_s",
};

struct RtcStrings {
    std::string bm_error_s[3];
    std::string transform_2d_s[3];
    std::string transform_1d_s[3];
};

void read_strings(
    const AVSValue & value, std::string (&out)[3], const char * default_value,
    std::initializer_list<const char *> valid,
    const char * from, const char * to,
    const char * name, const char * prefix, IScriptEnvironment * env
) {
    const int size = value.Defined() ? value.ArraySize() : 0;
    if (size > 3) {
        env->ThrowError("%s: \"%s\" accepts at most 3 values", prefix, name);
    }
    for (int i = 0; i < 3; ++i) {
        if (i >= size) {
            out[i] = (i == 0) ? default_value : out[i - 1];
            continue;
        }
        std::string temp = value[i].AsString("");
        std::transform(temp.begin(), temp.end(), temp.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (std::find_if(valid.begin(), valid.end(),
                [&](const char * v) { return temp == v; }) == valid.end()) {
            env->ThrowError("%s: invalid '%s': %s", prefix, name, temp.c_str());
        }
        if (temp == from) {
            temp = to;
        }
        out[i] = std::move(temp);
    }
}

RtcStrings parse_rtc_strings(const AVSValue & args, const char * prefix, IScriptEnvironment * env) {
    RtcStrings s;
    read_strings(args[ARG_BM_ERROR_S], s.bm_error_s, "ssd",
        { "ssd", "sad", "zssd", "zsad", "ssd/norm" }, "ssd/norm", "ssd_norm",
        "bm_error_s", prefix, env);
    read_strings(args[ARG_TRANSFORM_2D_S], s.transform_2d_s, "dct",
        { "dct", "haar", "wht", "bior1.5" }, "bior1.5", "bior1_5",
        "transform_2d_s", prefix, env);
    read_strings(args[ARG_TRANSFORM_1D_S], s.transform_1d_s, "dct",
        { "dct", "haar", "wht", "bior1.5" }, "bior1.5", "bior1_5",
        "transform_1d_s", prefix, env);
    return s;
}

// Retains the primary context of a device for the lifetime of a filter.
struct PrimaryContext {
    CUdevice device {};
    CUcontext context {};
    bool retained {};

    PrimaryContext() = default;
    PrimaryContext(const PrimaryContext &) = delete;
    PrimaryContext & operator=(const PrimaryContext &) = delete;

    void open(int device_id, const char * prefix, IScriptEnvironment * env) {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("%s: %s", prefix, message.c_str());
        };
        throwOnError(cuInit(0));
        int device_count;
        throwOnError(cuDeviceGetCount(&device_count));
        if (device_id < 0 || device_id >= device_count) {
            set_error("invalid device ID (" + std::to_string(device_id) + ")");
        }
        throwOnError(cuDeviceGet(&device, device_id));
        throwOnError(cuDevicePrimaryCtxRetain(&context, device));
        retained = true;
    }

    ~PrimaryContext() {
        if (retained) {
            cuDevicePrimaryCtxRelease(device);
        }
    }
};

struct ContextScope {
    bool pushed {};

    ContextScope(CUcontext context, const char * prefix, IScriptEnvironment * env) {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("%s: %s", prefix, message.c_str());
        };
        throwOnError(cuCtxPushCurrent(context));
        pushed = true;
    }

    ContextScope(const ContextScope &) = delete;
    ContextScope & operator=(const ContextScope &) = delete;

    ~ContextScope() {
        if (pushed) {
            cuCtxPopCurrent(nullptr);
        }
    }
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

float parse_extractor(const AVSValue & args) {
    const int exponent = args[ARG_EXTRACTOR_EXP].AsInt(0);
    return exponent ? std::ldexp(1.0f, exponent) : 0.0f;
}

// ---------------------------------------------------------------------------
// BM3D_RTC
// ---------------------------------------------------------------------------

class BM3DRTC : public GenericVideoFilter {
    PClip ref_;
    Params p_;
    PlaneLayout layout_;
    VideoInfo src_vi_;
    bool v8_;

    int num_copy_engines_ {};
    int d_pitch_ {};

    // declaration order matters: the context outlives modules and resources
    PrimaryContext ctx_;
    ticket_semaphore semaphore_;
    std::array<Resource<CUmodule, cuModuleUnload>, 3> modules_ {};
    std::vector<CUDA_Resource> resources_;
    std::mutex resources_lock_;

    struct Lease {
        BM3DRTC * owner;
        CUDA_Resource resource;

        static CUDA_Resource take(BM3DRTC * o) {
            o->semaphore_.acquire();
            std::lock_guard lock { o->resources_lock_ };
            CUDA_Resource r = std::move(o->resources_.back());
            o->resources_.pop_back();
            return r;
        }

        explicit Lease(BM3DRTC * o) : owner(o), resource(take(o)) {}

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

    void release_gpu() noexcept {
        if (!ctx_.retained) {
            return;
        }
        if (cuCtxPushCurrent(ctx_.context) == CUDA_SUCCESS) {
            resources_.clear();
            for (auto & module : modules_) {
                module = CUmodule {};
            }
            cuCtxPopCurrent(nullptr);
        }
    }

public:
    BM3DRTC(const AVSValue & args, IScriptEnvironment * env)
        : GenericVideoFilter(args[ARG_CLIP].AsClip()),
          ref_(args[ARG_REF].Defined() ? args[ARG_REF].AsClip() : nullptr),
          p_(parse_common(args, "BM3D_RTC", env)),
          layout_(plane_layout(vi)),
          src_vi_(vi),
          v8_(has_interface_v8(env))
    {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3D_RTC: %s", message.c_str());
        };

        const RtcStrings strings = parse_rtc_strings(args, "BM3D_RTC", env);
        const float extractor = parse_extractor(args);
        num_copy_engines_ = args[ARG_FAST].AsBool(true) ? kFast : 1;

        const int width = src_vi_.width;
        const int height = src_vi_.height;
        const int radius = p_.radius;
        const bool final_ = p_.final_;
        const bool chroma = p_.chroma;

        float sigma[3];
        for (int i = 0; i < 3; ++i) {
            sigma[i] = p_.scaled_sigma(i);
        }

        ctx_.open(args[ARG_DEVICE_ID].AsInt(0), "BM3D_RTC", env);

        try {
            ContextScope scope { ctx_.context, "BM3D_RTC", env };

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
            CUfunction functions[3] {};
            for (int i = 0; i < num_copy_engines_; ++i) {
                Resource<CUdeviceptr, cuMemFree> d_src {};
                if (i == 0) {
                    throwOnError(cuMemAllocPitch(
                        &d_src.data, &d_pitch, max_width * sizeof(float), source_rows, 4));
                    if (d_pitch > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                        set_error("device pitch exceeds the supported range");
                    }
                    d_stride = static_cast<int>(d_pitch / sizeof(float));
                    d_pitch_ = static_cast<int>(d_pitch);
                } else {
                    throwOnError(cuMemAlloc(&d_src.data, source_rows * d_pitch));
                }

                Resource<CUdeviceptr, cuMemFree> d_res {};
                throwOnError(cuMemAlloc(&d_res.data, result_rows * d_pitch));

                Resource<float *, cuMemFreeHost> h_res {};
                throwOnError(cuMemAllocHost(reinterpret_cast<void **>(&h_res.data),
                    buffer_rows * d_pitch));

                Resource<CUstream, cuStreamDestroy> stream {};
                throwOnError(cuStreamCreate(&stream.data, CU_STREAM_NON_BLOCKING));

                std::array<Resource<CUgraphExec, cuGraphExecDestroy>, 3> graphexecs {};
                if (chroma) {
                    if (i == 0) {
                        const auto result = compile(
                            width, height, d_stride,
                            sigma[0], p_.block_step[0], p_.bm_range[0],
                            radius, p_.ps_num[0], p_.ps_range[0],
                            true, sigma[1], sigma[2],
                            final_, false,
                            strings.bm_error_s[0],
                            strings.transform_2d_s[0], strings.transform_1d_s[0],
                            extractor,
                            ctx_.device);
                        if (std::holds_alternative<CUmodule>(result)) {
                            modules_[0] = std::get<CUmodule>(result);
                        } else {
                            set_error(std::get<std::string>(result));
                        }
                        throwOnError(cuModuleGetFunction(&functions[0], modules_[0], "bm3d"));
                    }

                    const auto result = get_graphexec(
                        d_res, d_src, h_res,
                        width, height, d_stride,
                        p_.block_step[0], radius, true, final_, ctx_.context,
                        functions[0]);
                    if (std::holds_alternative<CUgraphExec>(result)) {
                        graphexecs[0] = std::get<CUgraphExec>(result);
                    } else {
                        set_error(std::get<std::string>(result));
                    }
                } else {
                    for (int plane = 0; plane < layout_.count; ++plane) {
                        if (!p_.process[plane]) {
                            continue;
                        }
                        const int pw = plane_width(src_vi_, plane, layout_);
                        const int ph = plane_height(src_vi_, plane, layout_);

                        if (i == 0) {
                            const auto result = compile(
                                pw, ph, d_stride,
                                sigma[plane], p_.block_step[plane], p_.bm_range[plane],
                                radius, p_.ps_num[plane], p_.ps_range[plane],
                                false, 0.0f, 0.0f, final_, false,
                                strings.bm_error_s[plane],
                                strings.transform_2d_s[plane], strings.transform_1d_s[plane],
                                extractor,
                                ctx_.device);
                            if (std::holds_alternative<CUmodule>(result)) {
                                modules_[plane] = std::get<CUmodule>(result);
                            } else {
                                set_error(std::get<std::string>(result));
                            }
                            throwOnError(cuModuleGetFunction(
                                &functions[plane], modules_[plane], "bm3d"));
                        }

                        const auto result = get_graphexec(
                            d_res, d_src, h_res,
                            pw, ph, d_stride,
                            p_.block_step[plane], radius, false, final_, ctx_.context,
                            functions[plane]);
                        if (std::holds_alternative<CUgraphExec>(result)) {
                            graphexecs[plane] = std::get<CUgraphExec>(result);
                        } else {
                            set_error(std::get<std::string>(result));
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
        } catch (...) {
            release_gpu();
            throw;
        }

        if (radius) {
            child->SetCacheHints(CACHE_WINDOW, 2 * radius + 1);
            if (ref_) {
                ref_->SetCacheHints(CACHE_WINDOW, 2 * radius + 1);
            }
        }
        vi = bm3d_output_vi(vi, radius, "BM3D_RTC", env);
    }

    ~BM3DRTC() override {
        release_gpu();
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("BM3D_RTC: %s", message.c_str());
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

        Lease lease { this };
        CUDA_Resource & resource = lease.resource;

        float * const h_res = resource.h_res;
        CUstream stream = resource.stream;
        const int d_pitch = d_pitch_;
        const int d_stride = d_pitch / static_cast<int>(sizeof(float));

        ContextScope scope { ctx_.context, "BM3D_RTC", env };

        if (p_.chroma) {
            const int width = src->GetRowSize(PLANAR_Y) / static_cast<int>(sizeof(float));
            const int height = src->GetHeight(PLANAR_Y);
            const int width_bytes = width * static_cast<int>(sizeof(float));

            CUgraphExec graphexec = resource.graphexecs[0];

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

            throwOnError(cuGraphLaunch(graphexec, stream));
            throwOnError(cuStreamSynchronize(stream));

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

                CUgraphExec graphexec = resource.graphexecs[i];

                float * h_src = h_res;
                for (int k = 0; k < num_input_frames; ++k) {
                    bitblt(
                        h_src, d_pitch,
                        srcs[k]->GetReadPtr(plane), srcs[k]->GetPitch(plane),
                        width_bytes, height);
                    h_src += static_cast<std::size_t>(d_stride) * height;
                }

                throwOnError(cuGraphLaunch(graphexec, stream));
                throwOnError(cuStreamSynchronize(stream));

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
// BM3Dv2_RTC rolling temporal mode
// ---------------------------------------------------------------------------

struct RollingResource {
    Resource<CUdeviceptr, cuMemFree> d_src;
    Resource<CUdeviceptr, cuMemFree> d_scratch;
    Resource<CUdeviceptr, cuMemFree> d_accum;
    Resource<float *, cuMemFreeHost> h_src;
    Resource<float *, cuMemFreeHost> h_output;
    Resource<CUdeviceptr, cuMemFree> d_params;
    Resource<int *, cuMemFreeHost> h_params;
    Resource<CUstream, cuStreamDestroy> stream;
    Resource<CUgraphExec, cuGraphExecDestroy> graphexec;
};

class RollingRTC : public GenericVideoFilter {
    PClip ref_;
    Params p_;
    PlaneLayout layout_;
    bool v8_;

    int radius_ {};
    int chunk_size_ {};
    int d_pitch_ {};

    std::size_t output_plane_rows_[3] {};
    std::size_t output_step_rows_[3] {};

    // declaration order matters: the context outlives modules and resources
    PrimaryContext ctx_;
    std::array<Resource<CUmodule, cuModuleUnload>, 3> modules_ {};
    RollingResource resource_ {};
    std::mutex resource_lock_;
    RollingCache cache_;

    void release_gpu() noexcept {
        if (!ctx_.retained) {
            return;
        }
        if (cuCtxPushCurrent(ctx_.context) == CUDA_SUCCESS) {
            resource_.graphexec = CUgraphExec {};
            resource_.stream = CUstream {};
            resource_.h_params = nullptr;
            resource_.d_params = CUdeviceptr {};
            resource_.h_output = nullptr;
            resource_.h_src = nullptr;
            resource_.d_accum = CUdeviceptr {};
            resource_.d_scratch = CUdeviceptr {};
            resource_.d_src = CUdeviceptr {};
            for (auto & module : modules_) {
                module = CUmodule {};
            }
            cuCtxPopCurrent(nullptr);
        }
    }

public:
    RollingRTC(const AVSValue & args, const RollingOptions & options, IScriptEnvironment * env)
        : GenericVideoFilter(args[ARG_CLIP].AsClip()),
          ref_(args[ARG_REF].Defined() ? args[ARG_REF].AsClip() : nullptr),
          p_(parse_common(args, "BM3Dv2_RTC rolling", env)),
          layout_(plane_layout(vi)),
          v8_(has_interface_v8(env))
    {
        constexpr const char * prefix = "BM3Dv2_RTC rolling";
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("%s: %s", prefix, message.c_str());
        };

        cache_.init(options.cache_chunks, options.cache_limit, options.cache_adaptive);

        const RtcStrings strings = parse_rtc_strings(args, prefix, env);
        const float extractor = parse_extractor(args);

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

        ctx_.open(args[ARG_DEVICE_ID].AsInt(0), prefix, env);

        try {
            ContextScope scope { ctx_.context, prefix, env };

            const int video_planes = layout_.count;
            const int subsampling_w = video_planes > 1 ? vi.GetPlaneWidthSubsampling(layout_.ids[1]) : 0;
            const int subsampling_h = video_planes > 1 ? vi.GetPlaneHeightSubsampling(layout_.ids[1]) : 0;

            std::vector<RollingGroup> groups;
            const int source_width = chunk_size + 4 * radius_;
            const int temporal_width = 2 * radius_ + 1;
            const int centers = chunk_size + 2 * radius_;
            const int clips = p_.final_ ? 2 : 1;
            const int graph_planes = p_.chroma ? 3 : 1;
            const int max_width = p_.process[0] ? width : width >> subsampling_w;
            const int max_height = p_.process[0] ? height : height >> subsampling_h;
            int process_mask = 0;
            for (int plane = 0; plane < video_planes; ++plane) {
                process_mask |= static_cast<int>(p_.process[plane]) << plane;
            }
            if (max_width > std::numeric_limits<int>::max() - 255 || max_height > 65535) {
                set_error("clip dimensions exceed CUDA grid limits");
            }
            std::size_t temporal_stride = static_cast<std::size_t>(max_width) * max_height;
            std::size_t source_offset = temporal_stride * source_width * graph_planes;
            std::size_t scratch_offset = temporal_stride * temporal_width * 2 * graph_planes;
            if (source_offset > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                scratch_offset > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                set_error("clip dimensions exceed CUDA indexing limits");
            }

            std::size_t source_rows = 0, output_rows = 0;
            if (p_.chroma) {
                source_rows = static_cast<std::size_t>(source_width) * height * clips * 3;
                output_rows = static_cast<std::size_t>(chunk_size) * 6 * height;
                groups.push_back({
                    0, 3, width, height, 0, 0, {}, {}, {},
                    sigma[0], sigma[1], sigma[2], p_.block_step[0], p_.bm_range[0],
                    p_.ps_num[0], p_.ps_range[0]
                });
                for (int plane = 0; plane < 3; ++plane) {
                    output_plane_rows_[plane] = static_cast<std::size_t>(plane) * 2 * height;
                    output_step_rows_[plane] = static_cast<std::size_t>(6) * height;
                }
            } else {
                for (int plane = 0; plane < video_planes; ++plane) {
                    if (!p_.process[plane]) {
                        continue;
                    }
                    const int pw = plane ? width >> subsampling_w : width;
                    const int ph = plane ? height >> subsampling_h : height;
                    groups.push_back({
                        plane, 1, pw, ph, source_rows,
                        output_rows, {}, {}, {}, sigma[plane], 0.0f, 0.0f,
                        p_.block_step[plane], p_.bm_range[plane], p_.ps_num[plane],
                        p_.ps_range[plane]
                    });
                    source_rows += static_cast<std::size_t>(clips) * source_width * ph;
                    output_plane_rows_[plane] = output_rows;
                    output_step_rows_[plane] = static_cast<std::size_t>(2) * ph;
                    output_rows += static_cast<std::size_t>(chunk_size) * 2 * ph;
                }
            }

            const std::size_t pitch_min = static_cast<std::size_t>(max_width) * sizeof(float);
            std::size_t pitch;
            throwOnError(cuMemAllocPitch(&resource_.d_src.data, &pitch, pitch_min, source_rows, 4));
            if (pitch > static_cast<std::size_t>(std::numeric_limits<int>::max()) || pitch % sizeof(float)) {
                set_error("device pitch exceeds the supported range");
            }
            d_pitch_ = static_cast<int>(pitch);
            const std::size_t d_stride = pitch / sizeof(float);
            temporal_stride = d_stride * max_height;
            source_offset = temporal_stride * source_width * graph_planes;
            scratch_offset = temporal_stride * temporal_width * 2 * graph_planes;
            if (source_offset > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                scratch_offset > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                set_error("device pitch exceeds CUDA indexing limits");
            }
            const std::size_t scratch_rows = static_cast<std::size_t>(graph_planes) *
                temporal_width * 2 * max_height;
            throwOnError(cuMemAlloc(&resource_.d_scratch.data, scratch_rows * pitch));
            throwOnError(cuMemAlloc(&resource_.d_accum.data, output_rows * pitch));
            throwOnError(cuMemAllocHost(
                reinterpret_cast<void **>(&resource_.h_src.data), source_rows * pitch));
            throwOnError(cuMemAllocHost(
                reinterpret_cast<void **>(&resource_.h_output.data), output_rows * pitch));
            const std::size_t params_bytes = (1 + static_cast<std::size_t>(centers)) * sizeof(int);
            throwOnError(cuMemAlloc(&resource_.d_params.data, params_bytes));
            throwOnError(cuMemAllocHost(
                reinterpret_cast<void **>(&resource_.h_params.data), params_bytes));
            throwOnError(cuStreamCreate(&resource_.stream.data, CU_STREAM_NON_BLOCKING));

            for (auto & group : groups) {
                const int plane = group.first_plane;
                const auto result = compile(
                    group.width, group.height, d_pitch_ / static_cast<int>(sizeof(float)),
                    group.sigma, group.block_step, group.bm_range,
                    radius_, group.ps_num, group.ps_range,
                    p_.chroma, p_.chroma ? sigma[1] : 0.0f,
                    p_.chroma ? sigma[2] : 0.0f,
                    p_.final_, true,
                    strings.bm_error_s[plane], strings.transform_2d_s[plane],
                    strings.transform_1d_s[plane],
                    extractor, ctx_.device);
                if (std::holds_alternative<std::string>(result)) {
                    set_error(std::get<std::string>(result));
                }
                modules_[plane] = std::get<CUmodule>(result);
                throwOnError(cuModuleGetFunction(&group.bm3d, modules_[plane], "bm3d"));
                throwOnError(cuModuleGetFunction(&group.scatter, modules_[plane], "rolling_scatter"));
                throwOnError(cuModuleGetFunction(&group.normalize, modules_[plane], "rolling_normalize"));
            }

            const auto graph = get_rolling_graphexec(
                resource_.d_accum, resource_.d_scratch, resource_.d_src,
                resource_.h_src, resource_.h_output, resource_.d_params,
                resource_.h_params, width, height, d_pitch_ / static_cast<int>(sizeof(float)),
                p_.block_step, radius_, chunk_size,
                process_mask, video_planes, subsampling_w, subsampling_h,
                p_.chroma, p_.final_, extractor, ctx_.context, groups);
            if (std::holds_alternative<std::string>(graph)) {
                set_error(std::get<std::string>(graph));
            }
            resource_.graphexec = std::get<CUgraphExec>(graph);
        } catch (...) {
            release_gpu();
            throw;
        }

        child->SetCacheHints(CACHE_WINDOW, chunk_size + 4 * radius_);
        if (ref_) {
            ref_->SetCacheHints(CACHE_WINDOW, chunk_size + 4 * radius_);
        }
    }

    ~RollingRTC() override {
        release_gpu();
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        if (auto cached = cache_.get(n)) {
            return *cached;
        }

        constexpr const char * prefix = "BM3Dv2_RTC rolling";
        const auto set_error = [&](const std::string & message) {
            env->ThrowError("%s: %s", prefix, message.c_str());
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

        ContextScope scope { ctx_.context, prefix, env };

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
            const int64_t frame = std::clamp<int64_t>(chunk_start_64 - radius_ + center, 0, clip_last);
            resource.h_params.data[1 + center] = static_cast<int>(frame - logical_first);
        }

        throwOnError(cuGraphLaunch(resource.graphexec, resource.stream));
        throwOnError(cuStreamSynchronize(resource.stream));

        std::vector<PVideoFrame> new_cache;
        new_cache.reserve(valid_outputs);
        for (int output = 0; output < valid_outputs; ++output) {
            const std::size_t source_index = static_cast<std::size_t>(chunk_start_64 + output - first_frame);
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

const std::string kBM3DArgs = std::string(kCommonArgs) + kGpuArgs + kRtcArgs;
const std::string kBM3Dv2Args = kBM3DArgs + kRollingArgs;

AVSValue __cdecl CreateBM3D(AVSValue args, void *, IScriptEnvironment * env) {
    return new BM3DRTC(args, env);
}

AVSValue __cdecl CreateBM3Dv2(AVSValue args, void *, IScriptEnvironment * env) {
    const RollingOptions options = parse_rolling_options(args, ARG_RTC_COUNT, "BM3Dv2_RTC", env);

    std::vector<int> planes;
    if (auto skip = v2_prepare(args, planes, "BM3Dv2_RTC", env)) {
        return *skip;
    }

    if (options.rolling) {
        return new RollingRTC(args, options, env);
    }

    return v2_compose(args, ARG_RTC_COUNT, kRtcArgNames, "BM3D_RTC", planes, env);
}

} // namespace

const AVS_Linkage * AVS_linkage = nullptr;

extern "C" AVS_PLUGIN_EXPORT const char * __stdcall AvisynthPluginInit3(
    IScriptEnvironment * env, const AVS_Linkage * const vectors
) {
    AVS_linkage = vectors;

    env->AddFunction("BM3D_RTC", kBM3DArgs.c_str(), CreateBM3D, nullptr);
    env->AddFunction("BM3Dv2_RTC", kBM3Dv2Args.c_str(), CreateBM3Dv2, nullptr);
    env->AddFunction("BM3D_VAggregate", kVAggregateArgs, CreateVAggregate, nullptr);

    return "BM3D algorithm implemented in CUDA (NVRTC)";
}
