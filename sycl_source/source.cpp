/*
 * AviSynth+ wrapper for BM3DSYCL
 * Port of VapourSynth-BM3DCUDA's bm3dsycl (Copyright (c) 2021 WolframRhodium)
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
#include <cstdint>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include "../common/avs_common.hpp"

#ifndef USE_DEFAULT_CONTEXT
    #if defined(SYCL_EXT_ONEAPI_DEFAULT_CONTEXT) && SYCL_EXT_ONEAPI_DEFAULT_CONTEXT >= 1
        #define USE_DEFAULT_CONTEXT 1
    #else
        #define USE_DEFAULT_CONTEXT 0
    #endif
#endif

using namespace bm3d_avs;

extern sycl::event launch(
    float * d_res, float * d_src, float * h_res,
    int width, int height, int stride,
    float sigma, int block_step, int bm_range,
    int radius, int ps_num, int ps_range,
    bool chroma, float sigma_u, float sigma_v,
    bool final_, float extractor,
    sycl::queue & queue
);

namespace {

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

struct SYCL_Resource {
    float * d_src {};
    float * d_res {};
    float * h_res {};
    std::unique_ptr<sycl::queue> stream;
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

std::vector<sycl::device> all_devices() {
    std::vector<sycl::device> devices;
    for (const auto & platform : sycl::platform::get_platforms()) {
        for (const auto & device : platform.get_devices()) {
            devices.emplace_back(device);
        }
    }
    return devices;
}

// ---------------------------------------------------------------------------
// BM3D_SYCL
// ---------------------------------------------------------------------------

class BM3DSYCL : public GenericVideoFilter {
    PClip ref_;
    Params p_;
    PlaneLayout layout_;
    VideoInfo src_vi_;
    bool v8_;

    float sigma_[3] {};
    float extractor_ {};
    int num_copy_engines_ {};

    std::unique_ptr<sycl::device> device_;
    std::unique_ptr<sycl::context> context_;

    ticket_semaphore semaphore_;
    std::vector<SYCL_Resource> resources_;
    std::mutex resources_lock_;

    struct Lease {
        BM3DSYCL * owner;
        SYCL_Resource resource;

        static SYCL_Resource take(BM3DSYCL * o) {
            o->semaphore_.acquire();
            std::lock_guard lock { o->resources_lock_ };
            SYCL_Resource r = std::move(o->resources_.back());
            o->resources_.pop_back();
            return r;
        }

        explicit Lease(BM3DSYCL * o) : owner(o), resource(take(o)) {}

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
        try {
            for (auto & resource : resources_) {
                if (resource.h_res) sycl::free(resource.h_res, *context_);
                if (resource.d_res) sycl::free(resource.d_res, *context_);
                if (resource.d_src) sycl::free(resource.d_src, *context_);
            }
            resources_.clear();
        } catch (...) {
        }
    }

public:
    BM3DSYCL(const AVSValue & args, IScriptEnvironment * env)
        : GenericVideoFilter(args[ARG_CLIP].AsClip()),
          ref_(args[ARG_REF].Defined() ? args[ARG_REF].AsClip() : nullptr),
          p_(parse_common(args, "BM3D_SYCL", env)),
          layout_(plane_layout(vi)),
          src_vi_(vi),
          v8_(has_interface_v8(env))
    {
        for (int i = 0; i < 3; ++i) {
            sigma_[i] = p_.scaled_sigma(i);
        }
        const int exponent = args[ARG_EXTRACTOR_EXP].AsInt(0);
        extractor_ = exponent ? std::ldexp(1.0f, exponent) : 0.0f;
        num_copy_engines_ = args[ARG_FAST].AsBool(true) ? kFast : 1;

        const int device_id = args[ARG_DEVICE_ID].AsInt(0);

        try {
            const auto devices = all_devices();
            if (device_id < 0 || device_id >= static_cast<int>(devices.size())) {
                env->ThrowError("BM3D_SYCL: invalid \"device_id\"");
            }
            device_ = std::make_unique<sycl::device>(devices[device_id]);

            #if USE_DEFAULT_CONTEXT
            try {
                context_ = std::make_unique<sycl::context>(
                    device_->get_platform().ext_oneapi_get_default_context());
            } catch (const std::runtime_error &) {
            #endif
                context_ = std::make_unique<sycl::context>(*device_);
            #if USE_DEFAULT_CONTEXT
            }
            #endif

            semaphore_.current.store(num_copy_engines_ - 1, std::memory_order::relaxed);
            resources_.reserve(num_copy_engines_);

            const std::size_t max_width = p_.process[0] || layout_.count == 1
                ? src_vi_.width : plane_width(src_vi_, 1, layout_);
            const std::size_t max_height = p_.process[0] || layout_.count == 1
                ? src_vi_.height : plane_height(src_vi_, 1, layout_);
            const std::size_t num_planes = p_.chroma ? 3 : 1;
            const std::size_t temporal_width = 2 * p_.radius + 1;

            for (int i = 0; i < num_copy_engines_; ++i) {
                SYCL_Resource resource;
                resource.d_src = sycl::malloc_device<float>(
                    ((p_.final_ ? 2 : 1) * num_planes * temporal_width * max_height) * max_width,
                    *device_, *context_);
                resource.d_res = sycl::malloc_device<float>(
                    num_planes * temporal_width * 2 * max_height * max_width,
                    *device_, *context_);
                resource.h_res = sycl::malloc_host<float>(
                    num_planes * temporal_width * 2 * max_height * max_width,
                    *context_);
                resource.stream = std::make_unique<sycl::queue>(*context_, *device_);
                const bool ok = resource.d_src && resource.d_res && resource.h_res;
                resources_.push_back(std::move(resource));
                if (!ok) {
                    env->ThrowError("BM3D_SYCL: memory allocation failed");
                }
            }
        } catch (const AvisynthError &) {
            release_gpu();
            throw;
        } catch (const std::exception & e) {
            release_gpu();
            env->ThrowError("BM3D_SYCL: %s", e.what());
        }

        if (p_.radius) {
            child->SetCacheHints(CACHE_WINDOW, 2 * p_.radius + 1);
            if (ref_) {
                ref_->SetCacheHints(CACHE_WINDOW, 2 * p_.radius + 1);
            }
        }
        vi = bm3d_output_vi(vi, p_.radius, "BM3D_SYCL", env);
    }

    ~BM3DSYCL() override {
        release_gpu();
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment * env) override {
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
        SYCL_Resource & resource = lease.resource;
        float * const h_res = resource.h_res;
        sycl::queue & stream = *resource.stream;

        const auto run = [&](auto && f) {
            try {
                f();
            } catch (const std::exception & e) {
                env->ThrowError("BM3D_SYCL: %s", e.what());
            }
        };

        if (p_.chroma) {
            const int width = src->GetRowSize(PLANAR_Y) / static_cast<int>(sizeof(float));
            const int height = src->GetHeight(PLANAR_Y);
            const int d_stride = width;
            const int d_pitch = d_stride * static_cast<int>(sizeof(float));
            const int width_bytes = width * static_cast<int>(sizeof(float));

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

            run([&] {
                launch(
                    resource.d_res, resource.d_src, resource.h_res,
                    width, height, d_stride,
                    sigma_[0], p_.block_step[0], p_.bm_range[0],
                    radius, p_.ps_num[0], p_.ps_range[0],
                    true, sigma_[1], sigma_[2],
                    final_, extractor_,
                    stream
                ).wait();
            });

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
                const int d_stride = width;
                const int d_pitch = d_stride * static_cast<int>(sizeof(float));
                const int width_bytes = width * static_cast<int>(sizeof(float));

                float * h_src = h_res;
                for (int k = 0; k < num_input_frames; ++k) {
                    bitblt(
                        h_src, d_pitch,
                        srcs[k]->GetReadPtr(plane), srcs[k]->GetPitch(plane),
                        width_bytes, height);
                    h_src += static_cast<std::size_t>(d_stride) * height;
                }

                run([&] {
                    launch(
                        resource.d_res, resource.d_src, resource.h_res,
                        width, height, d_stride,
                        sigma_[i], p_.block_step[i], p_.bm_range[i],
                        radius, p_.ps_num[i], p_.ps_range[i],
                        false, 0.0f, 0.0f,
                        final_, extractor_,
                        stream
                    ).wait();
                });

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
// BM3D_SYCL_DeviceInfo: returns a multi-line description of a SYCL device
// ---------------------------------------------------------------------------

AVSValue __cdecl DeviceInfo(AVSValue args, void *, IScriptEnvironment * env) {
    const int device_id = args[0].AsInt(0);

    try {
        const auto devices = all_devices();
        if (device_id < 0 || device_id >= static_cast<int>(devices.size())) {
            env->ThrowError("BM3D_SYCL_DeviceInfo: invalid \"device_id\"");
        }

        using namespace sycl::info;
        const auto & device = devices[device_id];
        std::ostringstream out;

        {
            const auto & platform = device.get_info<device::platform>();
            out << "platform_name: " << platform.get_info<platform::name>() << '\n';
            out << "platform_version: " << platform.get_info<platform::version>() << '\n';
        }

        out << "name: " << device.get_info<device::name>() << '\n';
        out << "is_available: " << device.get_info<device::is_available>() << '\n';
        out << "vendor: " << device.get_info<device::vendor>() << '\n';
        out << "driver_version: " << device.get_info<device::driver_version>() << '\n';
        out << "version: " << device.get_info<device::version>() << '\n';

        try {
            const auto sub_group_sizes = device.get_info<device::sub_group_sizes>();
            out << "sub_group_sizes:";
            for (auto size : sub_group_sizes) {
                out << ' ' << size;
            }
            out << '\n';
        } catch (const sycl::exception &) {
            out << "sub_group_sizes: not supported\n";
        }

        out << "max_compute_units: " << device.get_info<device::max_compute_units>() << '\n';
        out << "local_mem_size: " << device.get_info<device::local_mem_size>() << '\n';
        out << "error_correction_support: " << device.get_info<device::error_correction_support>() << '\n';

        const char * type = "unknown";
        switch (device.get_info<device::device_type>()) {
            case device_type::cpu: type = "cpu"; break;
            case device_type::gpu: type = "gpu"; break;
            case device_type::accelerator: type = "accelerator"; break;
            case device_type::custom: type = "custom"; break;
            default: break;
        }
        out << "type: " << type << '\n';

        const char * cache = "unknown";
        switch (device.get_info<device::global_mem_cache_type>()) {
            case global_mem_cache_type::none: cache = "none"; break;
            case global_mem_cache_type::read_only: cache = "read_only"; break;
            case global_mem_cache_type::read_write: cache = "read_write"; break;
            default: break;
        }
        out << "global_mem_cache_type: " << cache << '\n';

        const char * local = "unknown";
        switch (device.get_info<device::local_mem_type>()) {
            case local_mem_type::none: local = "none"; break;
            case local_mem_type::local: local = "local"; break;
            case local_mem_type::global: local = "global"; break;
            default: break;
        }
        out << "local_mem_type: " << local;

        return env->SaveString(out.str().c_str());
    } catch (const AvisynthError &) {
        throw;
    } catch (const std::exception & e) {
        env->ThrowError("BM3D_SYCL_DeviceInfo: %s", e.what());
    }
    return AVSValue();
}

// ---------------------------------------------------------------------------
// Plugin interface
// ---------------------------------------------------------------------------

const std::string kBM3DArgs = std::string(kCommonArgs) + kGpuArgs;

AVSValue __cdecl CreateBM3D(AVSValue args, void *, IScriptEnvironment * env) {
    return new BM3DSYCL(args, env);
}

AVSValue __cdecl CreateBM3Dv2(AVSValue args, void *, IScriptEnvironment * env) {
    std::vector<int> planes;
    if (auto skip = v2_prepare(args, planes, "BM3Dv2_SYCL", env)) {
        return *skip;
    }
    return v2_compose(args, ARG_GPU_COUNT, kArgNames, "BM3D_SYCL", planes, env);
}

} // namespace

const AVS_Linkage * AVS_linkage = nullptr;

extern "C" AVS_PLUGIN_EXPORT const char * __stdcall AvisynthPluginInit3(
    IScriptEnvironment * env, const AVS_Linkage * const vectors
) {
    AVS_linkage = vectors;

    env->AddFunction("BM3D_SYCL", kBM3DArgs.c_str(), CreateBM3D, nullptr);
    env->AddFunction("BM3Dv2_SYCL", kBM3DArgs.c_str(), CreateBM3Dv2, nullptr);
    env->AddFunction("BM3D_VAggregate", kVAggregateArgs, CreateVAggregate, nullptr);
    env->AddFunction("BM3D_SYCL_DeviceInfo", "[device_id]i", DeviceInfo, nullptr);

    return "BM3D algorithm implemented in SYCL";
}
