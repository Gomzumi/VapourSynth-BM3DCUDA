// AviSynth+ wrapper for BM3DCPU
// Port of VapourSynth-BM3DCUDA's bm3dcpu (Copyright (c) 2021 WolframRhodium)
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../common/avs_common.hpp"

#include "kernel.hpp"
#include "cpuid.h"

using namespace bm3d_avs;

namespace {

void * aligned_malloc(std::size_t size, std::size_t alignment) noexcept {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void * p = nullptr;
    if (posix_memalign(&p, alignment, size) != 0) {
        return nullptr;
    }
    return p;
#endif
}

void aligned_free(void * p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct AlignedDeleter {
    void operator()(float * p) const noexcept { aligned_free(p); }
};
using AlignedBuffer = std::unique_ptr<float[], AlignedDeleter>;

AlignedBuffer make_buffer(std::size_t count) {
    auto p = static_cast<float *>(aligned_malloc(count * sizeof(float), 64));
    if (!p) {
        throw std::bad_alloc();
    }
    return AlignedBuffer { p };
}

template <bool temporal, bool chroma, bool final_>
void run(
    std::array<float * VS_RESTRICT, num_planes(chroma)> & dstps, int stride,
    const float ** srcps, const float ** refps,
    int width, int height,
    const std::array<float, num_planes(chroma)> & sigma,
    int block_step, int bm_range, int radius, int ps_num, int ps_range,
    float * buffer
) {
    if constexpr (final_) {
        if constexpr (temporal) {
            bm3d<true, chroma, true>(dstps, stride, srcps, refps, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, nullptr);
        } else {
            bm3d<false, chroma, true>(dstps, stride, srcps, refps, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, buffer);
        }
    } else {
        if constexpr (temporal) {
            bm3d<true, chroma, false>(dstps, stride, srcps, nullptr, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, nullptr);
        } else {
            bm3d<false, chroma, false>(dstps, stride, srcps, nullptr, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, buffer);
        }
    }
}

template <bool chroma>
void dispatch(
    std::array<float * VS_RESTRICT, num_planes(chroma)> & dstps, int stride,
    const float ** srcps, const float ** refps,
    int width, int height,
    const std::array<float, num_planes(chroma)> & sigma,
    int block_step, int bm_range, int radius, int ps_num, int ps_range,
    float * buffer, bool final_
) {
    if (final_) {
        if (radius) {
            run<true, chroma, true>(dstps, stride, srcps, refps, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, buffer);
        } else {
            run<false, chroma, true>(dstps, stride, srcps, refps, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, buffer);
        }
    } else {
        if (radius) {
            run<true, chroma, false>(dstps, stride, srcps, refps, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, buffer);
        } else {
            run<false, chroma, false>(dstps, stride, srcps, refps, width, height,
                sigma, block_step, bm_range, radius, ps_num, ps_range, buffer);
        }
    }
}

// The kernel addresses every input and output plane with one stride.
// Planes whose pitch differs (e.g. after Crop) are staged in temporary buffers.
struct Staging {
    std::vector<AlignedBuffer> temps;

    const float * input(const PVideoFrame & frame, int plane, int width, int height, int stride) {
        const auto * p = reinterpret_cast<const float *>(frame->GetReadPtr(plane));
        if (frame->GetPitch(plane) == stride * static_cast<int>(sizeof(float))) {
            return p;
        }
        temps.push_back(make_buffer(static_cast<std::size_t>(stride) * height));
        bitblt(temps.back().get(), stride * sizeof(float),
            p, frame->GetPitch(plane), width * sizeof(float), height);
        return temps.back().get();
    }
};

struct OutputPlane {
    float * ptr {};           // where the kernel writes
    float * target {};        // destination frame plane
    int target_pitch {};      // bytes
    AlignedBuffer temp;
};

class BM3DCPU : public GenericVideoFilter {
    PClip ref_;
    Params p_;
    PlaneLayout layout_;
    VideoInfo src_vi_;
    bool v8_;

    struct ThreadBuffer {
        AlignedBuffer data;
        std::size_t size {};
    };
    std::unordered_map<std::thread::id, ThreadBuffer> buffers_; // not used by V-BM3D
    std::shared_mutex buffers_lock_;

    float * thread_buffer(std::size_t size) {
        const auto id = std::this_thread::get_id();
        {
            std::shared_lock lock { buffers_lock_ };
            if (auto it = buffers_.find(id); it != buffers_.end() && it->second.size >= size) {
                return it->second.data.get();
            }
        }
        ThreadBuffer buffer { make_buffer(size), size };
        float * p = buffer.data.get();
        std::lock_guard lock { buffers_lock_ };
        buffers_[id] = std::move(buffer);
        return p;
    }

public:
    BM3DCPU(const AVSValue & args, IScriptEnvironment * env)
        : GenericVideoFilter(args[ARG_CLIP].AsClip()),
          ref_(args[ARG_REF].Defined() ? args[ARG_REF].AsClip() : nullptr),
          p_(parse_common(args, "BM3D_CPU", env)),
          layout_(plane_layout(vi)),
          src_vi_(vi),
          v8_(has_interface_v8(env))
    {
        if (p_.radius) {
            child->SetCacheHints(CACHE_WINDOW, 2 * p_.radius + 1);
            if (ref_) {
                ref_->SetCacheHints(CACHE_WINDOW, 2 * p_.radius + 1);
            }
        }
        vi = bm3d_output_vi(vi, p_.radius, "BM3D_CPU", env);
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
        const int radius = p_.radius;
        const int temporal_width = 2 * radius + 1;
        const int num_frames = src_vi_.num_frames;
        const bool final_ = p_.final_;

        std::vector<PVideoFrame> src_frames;
        std::vector<PVideoFrame> ref_frames;
        src_frames.reserve(temporal_width);
        for (int i = -radius; i <= radius; ++i) {
            src_frames.emplace_back(child->GetFrame(std::clamp(n + i, 0, num_frames - 1), env));
        }
        if (final_) {
            ref_frames.reserve(temporal_width);
            for (int i = -radius; i <= radius; ++i) {
                ref_frames.emplace_back(ref_->GetFrame(std::clamp(n + i, 0, num_frames - 1), env));
            }
        }
        const PVideoFrame & src_frame = src_frames[radius];

        PVideoFrame dst = make_bm3d_dst(
            vi, src_frame, layout_, p_.process, radius, p_.zero_init, v8_, env);

        const auto make_output = [&](int plane, int stride, int rows) {
            OutputPlane out;
            out.target = reinterpret_cast<float *>(dst->GetWritePtr(plane));
            out.target_pitch = dst->GetPitch(plane);
            if (out.target_pitch == stride * static_cast<int>(sizeof(float))) {
                out.ptr = out.target;
            } else {
                out.temp = make_buffer(static_cast<std::size_t>(stride) * rows);
                out.ptr = out.temp.get();
                if (radius == 0) {
                    // keep unprocessed content in sync (chroma mode skips planes)
                    bitblt(out.ptr, stride * sizeof(float), out.target, out.target_pitch,
                        dst->GetRowSize(plane), rows);
                }
            }
            return out;
        };
        const auto flush_output = [&](OutputPlane & out, int stride, int row_bytes, int rows) {
            if (out.temp) {
                bitblt(out.target, out.target_pitch, out.ptr, stride * sizeof(float), row_bytes, rows);
            }
        };

        Staging staging;

        if (p_.chroma) {
            constexpr bool chroma = true;

            const int width = src_frame->GetRowSize(PLANAR_Y) / static_cast<int>(sizeof(float));
            const int height = src_frame->GetHeight(PLANAR_Y);
            const int stride = dst->GetPitch(PLANAR_Y) / static_cast<int>(sizeof(float));
            const int out_rows = radius ? height * 2 * temporal_width : height;

            std::vector<const float *> srcps;
            srcps.reserve(3 * temporal_width);
            for (int i = 0; i < 3; ++i) {
                for (const auto & frame : src_frames) {
                    srcps.push_back(staging.input(frame, layout_.ids[i], width, height, stride));
                }
            }
            std::vector<const float *> refps;
            if (final_) {
                refps.reserve(3 * temporal_width);
                for (int i = 0; i < 3; ++i) {
                    for (const auto & frame : ref_frames) {
                        refps.push_back(staging.input(frame, layout_.ids[i], width, height, stride));
                    }
                }
            }

            OutputPlane outputs[3] {
                make_output(layout_.ids[0], stride, out_rows),
                make_output(layout_.ids[1], stride, out_rows),
                make_output(layout_.ids[2], stride, out_rows),
            };
            std::array<float * VS_RESTRICT, 3> dstps { outputs[0].ptr, outputs[1].ptr, outputs[2].ptr };

            const std::array<float, 3> sigma {
                p_.scaled_sigma(0), p_.scaled_sigma(1), p_.scaled_sigma(2)
            };

            float * buffer {};
            const std::size_t plane_elems = static_cast<std::size_t>(stride) * height;
            if (radius == 0) {
                const std::size_t size = plane_elems * 2 * num_planes(chroma);
                buffer = thread_buffer(size);
                std::memset(buffer, 0, size * sizeof(float));
            } else {
                for (float * dstp : dstps) {
                    std::memset(dstp, 0, plane_elems * 2 * temporal_width * sizeof(float));
                }
            }

            dispatch<chroma>(
                dstps, stride, srcps.data(), final_ ? refps.data() : nullptr,
                width, height, sigma,
                p_.block_step[0], p_.bm_range[0], radius, p_.ps_num[0], p_.ps_range[0],
                buffer, final_);

            for (int i = 0; i < 3; ++i) {
                if (radius || p_.process[i]) {
                    flush_output(outputs[i], stride, width * sizeof(float), out_rows);
                }
            }
        } else {
            constexpr bool chroma = false;

            for (int logical = 0; logical < layout_.count; ++logical) {
                if (!p_.process[logical]) {
                    continue;
                }
                const int plane = layout_.ids[logical];

                const int width = src_frame->GetRowSize(plane) / static_cast<int>(sizeof(float));
                const int height = src_frame->GetHeight(plane);
                const int stride = dst->GetPitch(plane) / static_cast<int>(sizeof(float));
                const int out_rows = radius ? height * 2 * temporal_width : height;

                std::vector<const float *> srcps;
                srcps.reserve(temporal_width);
                for (const auto & frame : src_frames) {
                    srcps.push_back(staging.input(frame, plane, width, height, stride));
                }
                std::vector<const float *> refps;
                if (final_) {
                    refps.reserve(temporal_width);
                    for (const auto & frame : ref_frames) {
                        refps.push_back(staging.input(frame, plane, width, height, stride));
                    }
                }

                OutputPlane output = make_output(plane, stride, out_rows);
                std::array<float * VS_RESTRICT, 1> dstps { output.ptr };
                const std::array<float, 1> sigma { p_.scaled_sigma(logical) };

                float * buffer {};
                const std::size_t plane_elems = static_cast<std::size_t>(stride) * height;
                if (radius == 0) {
                    const std::size_t size = plane_elems * 2 * num_planes(chroma);
                    buffer = thread_buffer(size);
                    std::memset(buffer, 0, size * sizeof(float));
                } else {
                    std::memset(dstps[0], 0, plane_elems * 2 * temporal_width * sizeof(float));
                }

                dispatch<chroma>(
                    dstps, stride, srcps.data(), final_ ? refps.data() : nullptr,
                    width, height, sigma,
                    p_.block_step[logical], p_.bm_range[logical], radius,
                    p_.ps_num[logical], p_.ps_range[logical],
                    buffer, final_);

                flush_output(output, stride, width * sizeof(float), out_rows);
            }
        }

        // aggregation() uses non-temporal stores
        _mm_sfence();

        if (radius) {
            set_vbm3d_props(dst, radius, p_.process, v8_, env);
        }

        return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int) override {
        return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
};

AVSValue __cdecl CreateBM3D(AVSValue args, void *, IScriptEnvironment * env) {
    if (!cpu_supports_avx2()) {
        env->ThrowError("BM3D_CPU: requires AVX2-capable cpu");
    }
    return new BM3DCPU(args, env);
}

AVSValue __cdecl CreateBM3Dv2(AVSValue args, void *, IScriptEnvironment * env) {
    std::vector<int> planes;
    if (auto skip = v2_prepare(args, planes, "BM3Dv2_CPU", env)) {
        return *skip;
    }
    return v2_compose(args, ARG_COMMON_COUNT, kArgNames, "BM3D_CPU", planes, env);
}

} // namespace

const AVS_Linkage * AVS_linkage = nullptr;

extern "C" AVS_PLUGIN_EXPORT const char * __stdcall AvisynthPluginInit3(
    IScriptEnvironment * env, const AVS_Linkage * const vectors
) {
    AVS_linkage = vectors;

    env->AddFunction("BM3D_CPU", kCommonArgs, CreateBM3D, nullptr);
    env->AddFunction("BM3Dv2_CPU", kCommonArgs, CreateBM3Dv2, nullptr);
    env->AddFunction("BM3D_VAggregate", kVAggregateArgs, CreateVAggregate, nullptr);

    return "BM3D algorithm implemented in AVX and AVX2 intrinsics";
}
