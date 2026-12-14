/*
 * AviSynth+ glue shared by all BM3D backends
 * Port of VapourSynth-BM3DCUDA (Copyright (c) 2021 WolframRhodium)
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
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#endif

#include <avisynth.h>

// older AviSynth+ headers lack this macro
#ifndef AVS_PLUGIN_EXPORT
#   ifdef _WIN32
#       define AVS_PLUGIN_EXPORT __declspec(dllexport)
#   else
#       define AVS_PLUGIN_EXPORT __attribute__((visibility("default")))
#   endif
#endif

#ifndef AVS_RESTRICT
#   if defined(_MSC_VER)
#       define AVS_RESTRICT __restrict
#   else
#       define AVS_RESTRICT __restrict__
#   endif
#endif

namespace bm3d_avs {

// ---------------------------------------------------------------------------
// Argument layout
//
// Every backend registers the same leading arguments, in this order:
//
//   0 clip, 1 ref, 2 sigma, 3 block_step, 4 bm_range, 5 radius,
//   6 ps_num, 7 ps_range, 8 chroma, 9 zero_init
//
// GPU backends append device_id, fast, extractor_exp (10, 11, 12).
// The RTC backend appends bm_error_s, transform_2d_s, transform_1d_s.
// BM3Dv2 appends temporal_mode, rolling_chunk, rolling_cache_chunks,
// rolling_cache_limit at the very end (rolling is CUDA / RTC only).
// ---------------------------------------------------------------------------

enum CommonArg : int {
    ARG_CLIP = 0,
    ARG_REF,
    ARG_SIGMA,
    ARG_BLOCK_STEP,
    ARG_BM_RANGE,
    ARG_RADIUS,
    ARG_PS_NUM,
    ARG_PS_RANGE,
    ARG_CHROMA,
    ARG_ZERO_INIT,
    ARG_COMMON_COUNT
};

enum GpuArg : int {
    ARG_DEVICE_ID = ARG_COMMON_COUNT,
    ARG_FAST,
    ARG_EXTRACTOR_EXP,
    ARG_GPU_COUNT
};

inline constexpr const char * kCommonArgs =
    "c"
    "[ref]c"
    "[sigma]f*"
    "[block_step]i*"
    "[bm_range]i*"
    "[radius]i"
    "[ps_num]i*"
    "[ps_range]i*"
    "[chroma]b"
    "[zero_init]b";

inline constexpr const char * kGpuArgs =
    "[device_id]i"
    "[fast]b"
    "[extractor_exp]i";

inline constexpr const char * kRollingArgs =
    "[temporal_mode]s"
    "[rolling_chunk]i"
    "[rolling_cache_chunks]i"
    "[rolling_cache_limit]i";

// Names of all arguments by index, used to forward arguments with Invoke().
inline constexpr const char * kArgNames[] {
    nullptr, "ref", "sigma", "block_step", "bm_range", "radius",
    "ps_num", "ps_range", "chroma", "zero_init",
    "device_id", "fast", "extractor_exp",
};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

inline void bitblt(
    void * dstp, std::ptrdiff_t dst_pitch,
    const void * srcp, std::ptrdiff_t src_pitch,
    std::size_t row_bytes, int height
) noexcept {
    if (dst_pitch == src_pitch &&
        static_cast<std::size_t>(src_pitch) == row_bytes) {
        std::memcpy(dstp, srcp, row_bytes * static_cast<std::size_t>(height));
        return;
    }
    auto * d = static_cast<unsigned char *>(dstp);
    auto * s = static_cast<const unsigned char *>(srcp);
    for (int y = 0; y < height; ++y) {
        std::memcpy(d, s, row_bytes);
        d += dst_pitch;
        s += src_pitch;
    }
}

inline bool has_interface_v8(IScriptEnvironment * env) {
    try {
        env->CheckVersion(8);
        return true;
    } catch (const AvisynthError &) {
        return false;
    }
}

inline PVideoFrame new_frame(
    const VideoInfo & vi, const PVideoFrame & prop_src,
    bool v8, IScriptEnvironment * env
) {
    return v8 ? env->NewVideoFrameP(vi, &prop_src) : env->NewVideoFrame(vi);
}

// Logical plane order is Y,U,V for YUV and R,G,B for planar RGB, which is
// the order in which "sigma" and friends are given. Alpha is never filtered.
struct PlaneLayout {
    int count {};             // 1 (grey) or 3
    int ids[3] {};            // AviSynth plane ids in logical order
    bool has_alpha {};
};

inline PlaneLayout plane_layout(const VideoInfo & vi) {
    PlaneLayout layout;
    if (vi.IsY()) {
        layout.count = 1;
        layout.ids[0] = PLANAR_Y;
    } else if (vi.IsPlanarRGB() || vi.IsPlanarRGBA()) {
        layout.count = 3;
        layout.ids[0] = PLANAR_R;
        layout.ids[1] = PLANAR_G;
        layout.ids[2] = PLANAR_B;
    } else {
        layout.count = 3;
        layout.ids[0] = PLANAR_Y;
        layout.ids[1] = PLANAR_U;
        layout.ids[2] = PLANAR_V;
    }
    layout.has_alpha = vi.IsYUVA() || vi.IsPlanarRGBA();
    return layout;
}

inline bool is_float_planar(const VideoInfo & vi) {
    return vi.HasVideo() && vi.IsPlanar() && vi.ComponentSize() == 4;
}

inline bool is_yuv444(const VideoInfo & vi) {
    return (vi.IsYUV() || vi.IsYUVA()) && !vi.IsY() && vi.Is444();
}

inline int plane_width(const VideoInfo & vi, int logical, const PlaneLayout & layout) {
    return logical == 0 || vi.IsPlanarRGB() || vi.IsPlanarRGBA()
        ? vi.width
        : vi.width >> vi.GetPlaneWidthSubsampling(layout.ids[logical]);
}

inline int plane_height(const VideoInfo & vi, int logical, const PlaneLayout & layout) {
    return logical == 0 || vi.IsPlanarRGB() || vi.IsPlanarRGBA()
        ? vi.height
        : vi.height >> vi.GetPlaneHeightSubsampling(layout.ids[logical]);
}

inline void copy_plane(PVideoFrame & dst, const PVideoFrame & src, int plane) {
    bitblt(
        dst->GetWritePtr(plane), dst->GetPitch(plane),
        src->GetReadPtr(plane), src->GetPitch(plane),
        src->GetRowSize(plane), src->GetHeight(plane));
}

inline void zero_plane(PVideoFrame & dst, int plane) {
    std::memset(
        dst->GetWritePtr(plane), 0,
        static_cast<std::size_t>(dst->GetPitch(plane)) * dst->GetHeight(plane));
}

// ---------------------------------------------------------------------------
// Parameter parsing (shared semantics with the VapourSynth plugin)
// ---------------------------------------------------------------------------

template <typename T, typename Get, typename Check>
inline void read_array(
    const AVSValue & value, T (&out)[3], T default_value,
    Get get, Check check, const char * name,
    const std::string & prefix, IScriptEnvironment * env
) {
    const int size = value.Defined() ? value.ArraySize() : 0;
    if (size > 3) {
        env->ThrowError("%s: \"%s\" accepts at most 3 values", prefix.c_str(), name);
    }
    for (int i = 0; i < 3; ++i) {
        if (i < size) {
            out[i] = get(value[i]);
            if (const char * err = check(out[i]); err) {
                env->ThrowError("%s: \"%s\" %s", prefix.c_str(), name, err);
            }
        } else {
            out[i] = (i == 0) ? default_value : out[i - 1];
        }
    }
}

struct Params {
    float sigma[3] {};        // user values (unscaled)
    bool process[3] {};       // sigma != 0
    int block_step[3] {};
    int bm_range[3] {};
    int ps_num[3] {};
    int ps_range[3] {};
    int radius {};
    bool chroma {};
    bool zero_init {};
    bool final_ {};

    // "assumes grayscale input, hard_thr = 2.7"
    float scaled_sigma(int i) const noexcept {
        return sigma[i] * ((3.0f / 4.0f) / 255.0f * 64.0f * (final_ ? 1.0f : 2.7f));
    }
};

inline void read_sigma_process(
    const AVSValue & value, float (&sigma)[3], bool (&process)[3],
    const std::string & prefix, IScriptEnvironment * env
) {
    read_array(value, sigma, 3.0f,
        [](const AVSValue & v) { return static_cast<float>(v.AsFloat()); },
        [](float v) -> const char * { return v < 0.0f ? "must be non-negative" : nullptr; },
        "sigma", prefix, env);
    for (int i = 0; i < 3; ++i) {
        process[i] = !(sigma[i] < std::numeric_limits<float>::epsilon());
    }
}

// Validates clip / ref and reads the common arguments.
inline Params parse_common(
    const AVSValue & args, const std::string & prefix,
    IScriptEnvironment * env
) {
    Params p;

    const VideoInfo & vi = args[ARG_CLIP].AsClip()->GetVideoInfo();
    if (!is_float_planar(vi)) {
        env->ThrowError("%s: only 32 bit float planar input supported", prefix.c_str());
    }

    if (args[ARG_REF].Defined()) {
        const VideoInfo & ref_vi = args[ARG_REF].AsClip()->GetVideoInfo();
        if (!ref_vi.IsSameColorspace(vi)) {
            env->ThrowError("%s: \"ref\" must be of the same format as \"clip\"", prefix.c_str());
        }
        if (ref_vi.width != vi.width || ref_vi.height != vi.height) {
            env->ThrowError("%s: \"ref\" must be of the same dimensions as \"clip\"", prefix.c_str());
        }
        if (ref_vi.num_frames != vi.num_frames) {
            env->ThrowError("%s: \"ref\" must be of the same number of frames as \"clip\"", prefix.c_str());
        }
        p.final_ = true;
    }

    read_sigma_process(args[ARG_SIGMA], p.sigma, p.process, prefix, env);

    const auto as_int = [](const AVSValue & v) { return v.AsInt(); };

    read_array(args[ARG_BLOCK_STEP], p.block_step, 8, as_int,
        [](int v) -> const char * { return (v <= 0 || v > 8) ? "must be in range [1, 8]" : nullptr; },
        "block_step", prefix, env);
    read_array(args[ARG_BM_RANGE], p.bm_range, 9, as_int,
        [](int v) -> const char * { return v <= 0 ? "must be positive" : nullptr; },
        "bm_range", prefix, env);
    read_array(args[ARG_PS_NUM], p.ps_num, 2, as_int,
        [](int v) -> const char * { return (v <= 0 || v > 8) ? "must be in range [1, 8]" : nullptr; },
        "ps_num", prefix, env);
    read_array(args[ARG_PS_RANGE], p.ps_range, 4, as_int,
        [](int v) -> const char * { return v <= 0 ? "must be positive" : nullptr; },
        "ps_range", prefix, env);

    p.radius = args[ARG_RADIUS].AsInt(0);
    if (p.radius < 0) {
        env->ThrowError("%s: \"radius\" must be non-negative", prefix.c_str());
    }

    p.chroma = args[ARG_CHROMA].AsBool(false);
    if (p.chroma && !is_yuv444(vi)) {
        env->ThrowError("%s: clip format must be YUV444 when \"chroma\" is true", prefix.c_str());
    }

    p.zero_init = args[ARG_ZERO_INIT].AsBool(true);

    // the kernels work on 8x8 blocks
    const PlaneLayout layout = plane_layout(vi);
    for (int i = 0; i < layout.count; ++i) {
        if ((p.process[i] || (p.chroma && i == 0)) &&
            (plane_width(vi, i, layout) < 8 || plane_height(vi, i, layout) < 8)) {
            env->ThrowError("%s: every processed plane must be at least 8x8", prefix.c_str());
        }
    }

    return p;
}

// Output VideoInfo of BM3D: the V-BM3D intermediate clip is
// 2 * (2 * radius + 1) times as high as the input.
inline VideoInfo bm3d_output_vi(VideoInfo vi, int radius, const std::string & prefix, IScriptEnvironment * env) {
    if (radius) {
        const long long h = static_cast<long long>(vi.height) * 2 * (2 * radius + 1);
        if (h > std::numeric_limits<int>::max()) {
            env->ThrowError("%s: \"radius\" is too large", prefix.c_str());
        }
        vi.height = static_cast<int>(h);
    }
    return vi;
}

inline void set_vbm3d_props(
    PVideoFrame & dst, int radius, const bool (&process)[3],
    bool v8, IScriptEnvironment * env
) {
    if (!v8) {
        return;
    }
    AVSMap * props = env->getFramePropsRW(dst);
    env->propSetInt(props, "BM3D_V_radius", radius, PROPAPPENDMODE_REPLACE);
    const int64_t values[3] { process[0], process[1], process[2] };
    env->propSetIntArray(props, "BM3D_V_process", values, 3);
}

// Allocates the destination frame of BM3D.
//
// radius == 0: unprocessed planes (and alpha) are copied from the source.
// radius  > 0: intermediate frame; unprocessed planes (and alpha) are zeroed
//              when zero_init is set, processed planes are always zeroed by
//              the caller / the backend.
inline PVideoFrame make_bm3d_dst(
    const VideoInfo & out_vi, const PVideoFrame & src,
    const PlaneLayout & layout, const bool (&process)[3], int radius,
    bool zero_init, bool v8, IScriptEnvironment * env
) {
    PVideoFrame dst = new_frame(out_vi, src, v8, env);
    if (radius == 0) {
        for (int i = 0; i < layout.count; ++i) {
            if (!process[i]) {
                copy_plane(dst, src, layout.ids[i]);
            }
        }
        if (layout.has_alpha) {
            copy_plane(dst, src, PLANAR_A);
        }
    } else {
        for (int i = 0; i < layout.count; ++i) {
            if (zero_init && !process[i]) {
                zero_plane(dst, layout.ids[i]);
            }
        }
        if (layout.has_alpha) {
            zero_plane(dst, PLANAR_A);
        }
    }
    return dst;
}

// ---------------------------------------------------------------------------
// BM3D_VAggregate
// ---------------------------------------------------------------------------

class VAggregate : public GenericVideoFilter {
    PClip src_;               // may be null (legacy "BM3D_VAggregate(radius=r)" form)
    VideoInfo src_vi_;
    PlaneLayout layout_;
    int radius_ {};
    bool explicit_planes_;
    bool process_[3] {};
    bool v8_;

public:
    // planes: logical plane indices; empty -> taken from "BM3D_V_process"
    // radius: < 0 -> derived from the clip heights or the "BM3D_V_radius" property
    VAggregate(
        PClip intermediate, PClip src, const std::vector<int> & planes,
        bool explicit_planes, int radius, IScriptEnvironment * env
    ) : GenericVideoFilter(intermediate), src_(src),
        explicit_planes_(explicit_planes), v8_(has_interface_v8(env))
    {
        if (!is_float_planar(vi)) {
            env->ThrowError("BM3D_VAggregate: only 32 bit float planar input supported");
        }

        if (src_) {
            src_vi_ = src_->GetVideoInfo();
            if (!vi.IsSameColorspace(src_vi_) || vi.width != src_vi_.width) {
                env->ThrowError("BM3D_VAggregate: \"clip\" is not the V-BM3D output of \"src\"");
            }
            if (vi.num_frames != src_vi_.num_frames) {
                env->ThrowError("BM3D_VAggregate: \"clip\" and \"src\" must have the same number of frames");
            }
            const int ratio = src_vi_.height ? vi.height / src_vi_.height : 0;
            if (ratio < 6 || vi.height % src_vi_.height || (ratio - 2) % 4) {
                env->ThrowError(
                    "BM3D_VAggregate: \"clip\" must be the output of BM3D with radius > 0 on \"src\"");
            }
            radius_ = (ratio - 2) / 4;
            if (radius >= 0 && radius != radius_) {
                env->ThrowError("BM3D_VAggregate: \"radius\" does not match the V-BM3D clip (%d)", radius_);
            }
        } else {
            radius_ = radius;
            if (radius_ < 0 && v8_ && vi.num_frames > 0) {
                PVideoFrame frame = child->GetFrame(0, env);
                int error = 0;
                const int64_t r = env->propGetInt(env->getFramePropsRO(frame), "BM3D_V_radius", 0, &error);
                if (!error) {
                    radius_ = static_cast<int>(r);
                }
            }
            if (radius_ <= 0) {
                env->ThrowError("BM3D_VAggregate: give \"src\" or \"radius\" (the radius used in BM3D)");
            }
            const long long div = 2LL * (2 * radius_ + 1);
            if (vi.height % div) {
                env->ThrowError("BM3D_VAggregate: clip height does not match \"radius\" %d", radius_);
            }
            src_vi_ = vi;
            src_vi_.height = static_cast<int>(vi.height / div);
        }
        layout_ = plane_layout(src_vi_);

        for (int plane : planes) {
            if (plane < 0 || plane >= layout_.count) {
                env->ThrowError("BM3D_VAggregate: \"planes\" contains an out-of-range plane index");
            }
            if (process_[plane]) {
                env->ThrowError("BM3D_VAggregate: \"planes\" contains a duplicate plane index");
            }
            process_[plane] = true;
        }

        vi = src_vi_;
        child->SetCacheHints(CACHE_WINDOW, 2 * radius_ + 1);
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        const int num_frames = src_vi_.num_frames;
        const int radius = radius_;

        std::vector<PVideoFrame> vbm3d_frames;
        vbm3d_frames.reserve(2 * radius + 1);
        for (int i = n - radius; i <= n + radius; ++i) {
            vbm3d_frames.emplace_back(child->GetFrame(std::clamp(i, 0, num_frames - 1), env));
        }
        // without "src", frame properties come from the intermediate frame
        PVideoFrame src_frame = src_ ? src_->GetFrame(n, env) : vbm3d_frames[radius];

        bool process[3] { process_[0], process_[1], process_[2] };
        if (!explicit_planes_) {
            process[0] = process[1] = process[2] = true;
            if (v8_) {
                const AVSMap * props = env->getFramePropsRO(vbm3d_frames[radius]);
                int error = 0;
                const int64_t * values = env->propGetIntArray(props, "BM3D_V_process", &error);
                if (!error && values && env->propNumElements(props, "BM3D_V_process") >= 3) {
                    for (int i = 0; i < 3; ++i) {
                        process[i] = values[i] != 0;
                    }
                }
            }
        }

        PVideoFrame dst = new_frame(src_vi_, src_frame, v8_, env);
        if (v8_ && !src_) {
            AVSMap * props = env->getFramePropsRW(dst);
            env->propDeleteKey(props, "BM3D_V_radius");
            env->propDeleteKey(props, "BM3D_V_process");
        }
        if (layout_.has_alpha) {
            if (src_) {
                copy_plane(dst, src_frame, PLANAR_A);
            } else {
                zero_plane(dst, PLANAR_A);
            }
        }

        std::vector<float> buffer;
        std::vector<const float *> srcps(2 * radius + 1);

        for (int logical = 0; logical < layout_.count; ++logical) {
            const int plane = layout_.ids[logical];
            if (!process[logical]) {
                if (src_) {
                    copy_plane(dst, src_frame, plane);
                } else {
                    zero_plane(dst, plane);  // nothing to copy from without "src"
                }
                continue;
            }

            const int width = dst->GetRowSize(plane) / static_cast<int>(sizeof(float));
            const int height = dst->GetHeight(plane);
            const std::ptrdiff_t agg_stride = vbm3d_frames[0]->GetPitch(plane) / sizeof(float);
            const std::ptrdiff_t dst_stride = dst->GetPitch(plane) / sizeof(float);

            for (int i = 0; i < 2 * radius + 1; ++i) {
                srcps[i] = reinterpret_cast<const float *>(vbm3d_frames[i]->GetReadPtr(plane));
                if (vbm3d_frames[i]->GetPitch(plane) / static_cast<std::ptrdiff_t>(sizeof(float)) != agg_stride) {
                    env->ThrowError("BM3D_VAggregate: inconsistent pitch of intermediate frames");
                }
            }

            buffer.assign(2 * static_cast<std::size_t>(width), 0.0f);
            float * AVS_RESTRICT wdst = buffer.data();
            float * AVS_RESTRICT weight = buffer.data() + width;
            auto * dstp = reinterpret_cast<float *>(dst->GetWritePtr(plane));

            for (int y = 0; y < height; ++y) {
                std::fill(buffer.begin(), buffer.end(), 0.0f);
                for (int i = 0; i < 2 * radius + 1; ++i) {
                    // bm3d.VAggregate implements zero padding in temporal dimension
                    // here we implement replication padding
                    const float * agg_src = srcps[i] + (
                        static_cast<std::ptrdiff_t>(std::clamp(
                            2 * radius - i, n - num_frames + 1 + radius, n + radius))
                        * 2 * height + y) * agg_stride;
                    for (int x = 0; x < width; ++x) {
                        wdst[x] += agg_src[x];
                    }
                    agg_src += height * agg_stride;
                    for (int x = 0; x < width; ++x) {
                        weight[x] += agg_src[x];
                    }
                }
                for (int x = 0; x < width; ++x) {
                    dstp[x] = wdst[x] / weight[x];
                }
                dstp += dst_stride;
            }
        }

        return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int) override {
        return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
};

// BM3D_VAggregate(clip, clip "src", int[] "planes", int "radius")
// The old AviSynth port's form BM3D_VAggregate(clip, radius=r) is accepted too.
inline AVSValue __cdecl CreateVAggregate(AVSValue args, void *, IScriptEnvironment * env) {
    std::vector<int> planes;
    const bool explicit_planes = args[2].Defined();
    if (explicit_planes) {
        for (int i = 0; i < args[2].ArraySize(); ++i) {
            planes.push_back(args[2][i].AsInt());
        }
    }
    const int radius = args[3].AsInt(-1);
    if (args[3].Defined() && radius <= 0) {
        env->ThrowError("BM3D_VAggregate: \"radius\" must be positive");
    }
    PClip src = args[1].Defined() ? args[1].AsClip() : nullptr;
    return new VAggregate(args[0].AsClip(), src, planes, explicit_planes, radius, env);
}

inline constexpr const char * kVAggregateArgs = "c[src]c[planes]i*[radius]i";

// ---------------------------------------------------------------------------
// BM3Dv2: BM3D followed by VAggregate when radius > 0
// ---------------------------------------------------------------------------

// Returns the clip itself when no plane is processed, otherwise std::nullopt.
// Also fills the logical "planes" list that VAggregate should process.
inline std::optional<AVSValue> v2_prepare(
    const AVSValue & args, std::vector<int> & planes,
    const std::string & prefix, IScriptEnvironment * env
) {
    float sigma[3];
    bool process[3];
    read_sigma_process(args[ARG_SIGMA], sigma, process, prefix, env);

    PClip clip = args[ARG_CLIP].AsClip();
    const PlaneLayout layout = plane_layout(clip->GetVideoInfo());

    bool skip = true;
    for (int i = 0; i < layout.count; ++i) {
        skip &= !process[i];
        if (process[i]) {
            planes.push_back(i);
        }
    }
    if (skip) {
        return AVSValue(clip);
    }
    return std::nullopt;
}

// Invokes the backend BM3D function with the first `num_args` arguments and
// aggregates the result if radius > 0.
inline AVSValue v2_compose(
    const AVSValue & args, int num_args, const char * const * names,
    const char * bm3d_function, const std::vector<int> & planes,
    IScriptEnvironment * env
) {
    std::vector<AVSValue> values;
    std::vector<const char *> value_names;
    values.push_back(args[ARG_CLIP]);
    value_names.push_back(nullptr);
    for (int i = 1; i < num_args; ++i) {
        if (args[i].Defined()) {
            values.push_back(args[i]);
            value_names.push_back(names[i]);
        }
    }

    AVSValue result = env->Invoke(
        bm3d_function,
        AVSValue(values.data(), static_cast<int>(values.size())),
        value_names.data());

    if (args[ARG_RADIUS].AsInt(0) == 0) {
        // spatial BM3D handles everything itself
        return result;
    }

    return new VAggregate(result.AsClip(), args[ARG_CLIP].AsClip(), planes, true, -1, env);
}

// ---------------------------------------------------------------------------
// Rolling temporal mode options (CUDA / RTC)
// ---------------------------------------------------------------------------

struct RollingOptions {
    bool rolling {};
    int chunk {4};
    int cache_chunks {1};
    int cache_limit {16};
    bool cache_adaptive {};
};

inline RollingOptions parse_rolling_options(
    const AVSValue & args, int first_index, const std::string & prefix,
    IScriptEnvironment * env
) {
    const AVSValue & mode_v = args[first_index];
    const AVSValue & chunk_v = args[first_index + 1];
    const AVSValue & cache_chunks_v = args[first_index + 2];
    const AVSValue & cache_limit_v = args[first_index + 3];

    std::string mode = mode_v.Defined() ? mode_v.AsString() : "rolling";
    std::transform(mode.begin(), mode.end(), mode.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (mode != "legacy" && mode != "rolling") {
        env->ThrowError("%s: \"temporal_mode\" must be one of legacy or rolling", prefix.c_str());
    }

    RollingOptions o;
    const bool rolling_mode = mode == "rolling";

    if (chunk_v.Defined()) {
        if (!rolling_mode) {
            env->ThrowError("%s: \"rolling_chunk\" is valid only when temporal_mode is rolling", prefix.c_str());
        }
        o.chunk = chunk_v.AsInt();
        if (o.chunk < 1 || o.chunk > 64) {
            env->ThrowError("%s: \"rolling_chunk\" must be in range [1, 64]", prefix.c_str());
        }
    }
    if (cache_chunks_v.Defined()) {
        if (!rolling_mode) {
            env->ThrowError("%s: \"rolling_cache_chunks\" is valid only when temporal_mode is rolling", prefix.c_str());
        }
        o.cache_chunks = cache_chunks_v.AsInt();
        if (o.cache_chunks < 1 || o.cache_chunks > 64) {
            env->ThrowError("%s: \"rolling_cache_chunks\" must be in range [1, 64]", prefix.c_str());
        }
    }
    if (cache_limit_v.Defined()) {
        if (!rolling_mode) {
            env->ThrowError("%s: \"rolling_cache_limit\" is valid only when temporal_mode is rolling", prefix.c_str());
        }
        o.cache_limit = cache_limit_v.AsInt();
        if (o.cache_limit < 1 || o.cache_limit > 64) {
            env->ThrowError("%s: \"rolling_cache_limit\" must be in range [1, 64]", prefix.c_str());
        }
    }
    if (o.cache_limit < o.cache_chunks) {
        env->ThrowError(
            "%s: \"rolling_cache_limit\" must be greater than or equal to \"rolling_cache_chunks\"",
            prefix.c_str());
    }
    o.cache_adaptive = cache_limit_v.Defined() || !cache_chunks_v.Defined();
    if (!o.cache_adaptive) {
        o.cache_limit = o.cache_chunks;
    }

    const int radius = args[ARG_RADIUS].AsInt(0);
    if (mode_v.Defined() && rolling_mode && radius <= 0) {
        env->ThrowError("%s: rolling temporal mode requires radius greater than zero", prefix.c_str());
    }
    o.rolling = rolling_mode && radius > 0;
    return o;
}

// LRU cache of completed rolling chunks (final output frames).
class RollingCache {
public:
    void init(int cache_chunks, int cache_limit, bool adaptive) {
        cache_chunks_.store(cache_chunks, std::memory_order_relaxed);
        cache_limit_ = cache_limit;
        adaptive_ = adaptive;
    }

    std::optional<PVideoFrame> get(int n) {
        if (cache_chunks_.load(std::memory_order_relaxed) == 1) {
            std::shared_lock lock { lock_ };
            if (chunks_.empty()) return std::nullopt;
            const Chunk & cache = chunks_.front();
            const int offset = n - cache.start;
            if (offset < 0 || offset >= static_cast<int>(cache.frames.size())) {
                return std::nullopt;
            }
            return cache.frames[offset];
        }

        std::unique_lock lock { lock_ };
        for (auto it = chunks_.begin(); it != chunks_.end(); ++it) {
            const int offset = n - it->start;
            if (offset < 0 || offset >= static_cast<int>(it->frames.size())) continue;
            if (std::next(it) != chunks_.end()) {
                chunks_.splice(chunks_.end(), chunks_, it);
                it = std::prev(chunks_.end());
            }
            return it->frames[offset];
        }
        return std::nullopt;
    }

    void maybe_grow(int chunk_start) {
        if (!adaptive_) return;

        std::unique_lock lock { lock_ };
        if (cache_chunks_.load(std::memory_order_relaxed) >= cache_limit_) {
            return;
        }
        const auto evicted = std::find(evicted_.begin(), evicted_.end(), chunk_start);
        if (evicted == evicted_.end()) return;
        evicted_.erase(evicted);
        if (++reuse_events_ < 2) return;
        reuse_events_ = 0;
        cache_chunks_.fetch_add(1, std::memory_order_relaxed);
    }

    void insert(int start, std::vector<PVideoFrame> && frames) {
        std::list<Chunk> evicted;  // released outside of the lock
        std::unique_lock lock { lock_ };
        chunks_.push_back(Chunk { start, std::move(frames) });
        while (static_cast<int>(chunks_.size()) >
            cache_chunks_.load(std::memory_order_relaxed)) {
            evicted.splice(evicted.end(), chunks_, chunks_.begin());
            if (adaptive_) {
                evicted_.push_back(evicted.back().start);
                const std::size_t history_limit = std::max(
                    std::size_t { 8 }, static_cast<std::size_t>(cache_limit_) * 2);
                while (evicted_.size() > history_limit) {
                    evicted_.pop_front();
                }
            }
        }
        lock.unlock();
    }

private:
    struct Chunk {
        int start {};
        std::vector<PVideoFrame> frames;
    };

    std::atomic<int> cache_chunks_ { 1 };
    int cache_limit_ { 1 };
    bool adaptive_ {};
    std::shared_mutex lock_;
    std::list<Chunk> chunks_;
    std::deque<int> evicted_;
    int reuse_events_ {};
};

} // namespace bm3d_avs
