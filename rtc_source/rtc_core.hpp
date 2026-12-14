/*
 * NVRTC compilation and CUDA graph construction for BM3DCUDA_RTC (from VapourSynth-BM3DCUDA, unmodified apart from this header)
 * Copyright (c) 2021 WolframRhodium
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
#pragma once

#include <algorithm>
#include <atomic>
#include <array>
#include <cctype>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <ios>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <cuda.h>
#include <nvrtc.h>

#include "kernel.hpp"

#ifdef _MSC_VER
#   if defined (_WINDEF_) && defined(min) && defined(max)
#       undef min
#       undef max
#   endif
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#endif

using namespace std::string_literals;

#define checkError(expr) do {                                                         \
    if (CUresult result = expr; result != CUDA_SUCCESS) [[unlikely]] {                \
        const char * error_str;                                                       \
        cuGetErrorString(result, &error_str);                                         \
        return set_error("'"s + # expr + "' failed: " + error_str);                   \
    }                                                                                 \
} while(0)

#define checkNVRTCError(expr) do {                                                    \
    if (nvrtcResult result = expr; result != NVRTC_SUCCESS) [[unlikely]] {            \
        return set_error("'"s + # expr + "' failed: " + nvrtcGetErrorString(result)); \
    }                                                                                 \
} while(0)

#define PLUGIN_ID "com.wolframrhodium.bm3dcuda_rtc"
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
    T data;

    [[nodiscard]] constexpr Resource() noexcept = default;

    [[nodiscard]] constexpr Resource(T x) noexcept : data(x) {}

    [[nodiscard]] constexpr Resource(Resource&& other) noexcept
            : data(std::exchange(other.data, T{}))
    { }

    Resource& operator=(Resource&& other) noexcept {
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
            x = T{};
        }
    }

    Resource& operator=(T x) noexcept {
        deleter_(data);
        data = x;
        return *this;
    }

    constexpr ~Resource() noexcept {
        deleter_(data);
    }
};

struct CUDA_Resource {
    Resource<CUdeviceptr, cuMemFree> d_src;
    Resource<CUdeviceptr, cuMemFree> d_res;
    Resource<float *, cuMemFreeHost> h_res;
    Resource<CUstream, cuStreamDestroy> stream;
    std::array<Resource<CUgraphExec, cuGraphExecDestroy>, 3> graphexecs;
};

static std::variant<CUmodule, std::string> compile(
    int width, int height, int stride,
    float sigma, int block_step, int bm_range,
    int radius, int ps_num, int ps_range,
    bool chroma, float sigma_u, float sigma_v,
    bool final_, bool rolling,
    const std::string & bm_error_s,
    const std::string & transform_2d_s,
    const std::string & transform_1d_s,
    float extractor,
    CUdevice device
) {

    const auto set_error = [](const std::string & error_message) {
        return error_message;
    };

    std::ostringstream kernel_source_io;
    kernel_source_io
        << kernel_header_template
        << "#define transform_2d " << transform_2d_s << "\n"
        << "#define transform_1d " << transform_1d_s << "\n"
        << "#define bm_error " << bm_error_s << "\n"
        << std::hexfloat << std::boolalpha
        << "__device__ static const int width = " << width << ";\n"
        << "__device__ static const int height = " << height << ";\n"
        << "__device__ static const int stride = " << stride << ";\n"
        << "__device__ static const float sigma_y = " << sigma << ";\n"
        << "__device__ static const int block_step = " << block_step << ";\n"
        << "__device__ static const int bm_range = " << bm_range << ";\n"
        << "__device__ static const int _radius = " << radius << ";\n"
        << "__device__ static const int ps_num = " << ps_num << ";\n"
        << "__device__ static const int ps_range = " << ps_range << ";\n"
        << "__device__ static const float sigma_u = " << sigma_u << ";\n"
        << "__device__ static const float sigma_v = " << sigma_v << ";\n"
        << "__device__ static const bool temporal = " << (radius > 0) << ";\n"
        << "__device__ static const bool chroma = " << chroma << ";\n"
        << "__device__ static const bool final_ = " << final_ << ";\n"
        << "__device__ static const bool rolling = " << rolling << ";\n"
        << "__device__ static const float extractor = " << extractor << ";\n"
        << "__device__ static const float FLT_MAX = "
            << std::numeric_limits<float>::max() << ";\n"
        << "__device__ static const float FLT_EPSILON = "
            << std::numeric_limits<float>::epsilon() << ";\n"
        << kernel_source_template;
    const std::string kernel_source = kernel_source_io.str();

    nvrtcProgram program;
    checkNVRTCError(nvrtcCreateProgram(
        &program, kernel_source.c_str(), nullptr, 0, nullptr, nullptr));

    int major;
    checkError(cuDeviceGetAttribute(
        &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    int minor;
    checkError(cuDeviceGetAttribute(
        &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    int compute_capability = major * 10 + minor;

    // find maximum supported architecture
    int num_archs;
    checkNVRTCError(nvrtcGetNumSupportedArchs(&num_archs));
    const auto supported_archs = std::make_unique<int []>(num_archs);
    checkNVRTCError(nvrtcGetSupportedArchs(supported_archs.get()));
    bool generate_cubin = compute_capability <= supported_archs[num_archs - 1];

    const std::string arch_str = {
        generate_cubin ?
        "-arch=sm_" + std::to_string(compute_capability) :
        "-arch=compute_" + std::to_string(supported_archs[num_archs - 1])
    };

    const char * opts[] = {
        arch_str.c_str(),
        "-use_fast_math",
        "-std=c++17",
        "-modify-stack-limit=false"
    };

    if (nvrtcCompileProgram(program, int{std::ssize(opts)}, opts) != NVRTC_SUCCESS) {
        size_t log_size;
        checkNVRTCError(nvrtcGetProgramLogSize(program, &log_size));
        std::string error_message;
        error_message.resize(log_size);
        checkNVRTCError(nvrtcGetProgramLog(program, error_message.data()));
        return set_error(error_message);
    }

    std::unique_ptr<char[]> image;
    if (generate_cubin) {
        size_t cubin_size;
        checkNVRTCError(nvrtcGetCUBINSize(program, &cubin_size));
        image = std::make_unique<char[]>(cubin_size);
        checkNVRTCError(nvrtcGetCUBIN(program, image.get()));
    } else {
        size_t ptx_size;
        checkNVRTCError(nvrtcGetPTXSize(program, &ptx_size));
        image = std::make_unique<char[]>(ptx_size);
        checkNVRTCError(nvrtcGetPTX(program, image.get()));
    }

    checkNVRTCError(nvrtcDestroyProgram(&program));

    CUmodule module_;
    checkError(cuModuleLoadData(&module_, image.get()));

    return module_;
}

static std::variant<CUgraphExec, std::string> get_graphexec(
    CUdeviceptr d_res, CUdeviceptr d_src, float * h_res,
    int width, int height, int stride,
    int block_step, int radius, bool chroma,
    bool final_, CUcontext context, CUfunction function
) noexcept {

    const auto set_error = [](const std::string & error_message) {
        return error_message;
    };

    size_t pitch { stride * sizeof(float) };
    int temporal_width { 2 * radius + 1 };
    int num_planes { chroma ? 3 : 1 };

    CUgraph graph_;
    checkError(cuGraphCreate(&graph_, 0));
    Resource<CUgraph, cuGraphDestroy> graph { graph_ };

    CUgraphNode n_HtoD;
    {
        size_t logical_height {
            static_cast<size_t>((final_ ? 2 : 1) * num_planes * temporal_width * height)
        };

        CUDA_MEMCPY3D copy_params {
            .srcMemoryType = CU_MEMORYTYPE_HOST,
            .srcHost = h_res,
            .srcPitch = pitch,
            .dstMemoryType = CU_MEMORYTYPE_DEVICE,
            .dstDevice = d_src,
            .dstPitch = pitch,
            .WidthInBytes = width * sizeof(float),
            .Height = logical_height,
            .Depth = 1,
        };

        checkError(cuGraphAddMemcpyNode(&n_HtoD, graph, nullptr, 0, &copy_params, context));
    }

    CUgraphNode n_memset;
    {
        size_t logical_height {
            static_cast<size_t>(num_planes * temporal_width * 2 * height)
        };

        CUDA_MEMSET_NODE_PARAMS memset_params {
            .dst = d_res,
            .pitch = pitch,
            .value = 0,
            .elementSize = 4,
            .width = static_cast<size_t>(width),
            .height = logical_height
        };

        checkError(cuGraphAddMemsetNode(&n_memset, graph, nullptr, 0, &memset_params, context));
    }

    CUgraphNode n_kernel;
    {
        CUgraphNode dependencies[] { n_HtoD, n_memset };
        int source_temporal_width = temporal_width;
        CUdeviceptr rolling_params {};
        int center = 0;

        void * kernel_args[] {
            &d_res, &d_src,
            &source_temporal_width, &rolling_params, &center
        };

        CUDA_KERNEL_NODE_PARAMS node_params {
            .func = function,
            .gridDimX = static_cast<unsigned int>((width + (4 * block_step - 1)) / (4 * block_step)),
            .gridDimY = static_cast<unsigned int>((height + (block_step - 1)) / block_step),
            .gridDimZ = 1,
            .blockDimX = 32,
            .blockDimY = 1,
            .blockDimZ = 1,
            .sharedMemBytes = 0,
            .kernelParams = kernel_args,
        };

        checkError(cuGraphAddKernelNode(
            &n_kernel, graph, dependencies, std::size(dependencies), &node_params));
    }

    CUgraphNode n_DtoH;
    {
        CUgraphNode dependencies[] { n_kernel };
        size_t logical_height {
            static_cast<size_t>(num_planes * temporal_width * 2 * height)
        };
        CUDA_MEMCPY3D copy_params {
            .srcMemoryType = CU_MEMORYTYPE_DEVICE,
            .srcDevice = d_res,
            .srcPitch = pitch,
            .dstMemoryType = CU_MEMORYTYPE_HOST,
            .dstHost = h_res,
            .dstPitch = pitch,
            .WidthInBytes = width * sizeof(float),
            .Height = logical_height,
            .Depth = 1,
        };

        checkError(cuGraphAddMemcpyNode(
            &n_DtoH, graph, dependencies, std::size(dependencies), &copy_params, context));
    }

    CUgraphExec graphexec;
#if CUDA_VERSION >= 12000
    checkError(cuGraphInstantiate(&graphexec, graph, 0));
#else // CUDA_VERSION >= 12000
    checkError(cuGraphInstantiate(&graphexec, graph, nullptr, nullptr, 0));
#endif // CUDA_VERSION >= 12000

    return graphexec;
}

struct RollingGroup {
    int first_plane;
    int planes;
    int width;
    int height;
    size_t source_row;
    size_t accum_row;
    CUfunction bm3d;
    CUfunction scatter;
    CUfunction normalize;
    float sigma;
    float sigma_u;
    float sigma_v;
    int block_step;
    int bm_range;
    int ps_num;
    int ps_range;
};

static std::variant<CUgraphExec, std::string> get_rolling_graphexec(
    CUdeviceptr d_accum, CUdeviceptr d_scratch, CUdeviceptr d_src,
    float * h_src, float * h_output, CUdeviceptr d_params, int * h_params,
    int width, int height, int stride,
    const int block_step[3], int radius, int chunk_size,
    int process_mask, int video_planes, int subsampling_w, int subsampling_h,
    bool chroma, bool final_, float extractor, CUcontext context,
    const std::vector<RollingGroup> & groups
) {
    const auto set_error = [](const std::string & error_message) {
        return error_message;
    };
    const size_t pitch = static_cast<size_t>(stride) * sizeof(float);
    const int temporal_width = 2 * radius + 1;
    const int source_width = chunk_size + 4 * radius;
    const int centers = chunk_size + 2 * radius;
    const int copy_width = (process_mask & 1) ? width : width >> subsampling_w;
    size_t source_rows = 0;
    size_t accum_rows = 0;
    for (const auto & group : groups) {
        source_rows = std::max(source_rows,
            group.source_row + static_cast<size_t>(final_ ? 2 : 1) *
                group.planes * source_width * group.height);
        accum_rows = std::max(accum_rows,
            group.accum_row + static_cast<size_t>(chunk_size) *
                group.planes * 2 * group.height);
    }

    CUgraph graph_;
    checkError(cuGraphCreate(&graph_, 0));
    Resource<CUgraph, cuGraphDestroy> graph { graph_ };

    CUgraphNode source_copy;
    CUDA_MEMCPY3D source_params {
        .srcMemoryType = CU_MEMORYTYPE_HOST,
        .srcHost = h_src,
        .srcPitch = pitch,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE,
        .dstDevice = d_src,
        .dstPitch = pitch,
        .WidthInBytes = static_cast<size_t>(copy_width) * sizeof(float),
        .Height = source_rows,
        .Depth = 1,
    };
    checkError(cuGraphAddMemcpyNode(
        &source_copy, graph, nullptr, 0, &source_params, context));

    CUgraphNode params_copy;
    const size_t params_size = (1 + static_cast<size_t>(centers)) * sizeof(int);
    CUDA_MEMCPY3D params_params {
        .srcMemoryType = CU_MEMORYTYPE_HOST,
        .srcHost = h_params,
        .srcPitch = params_size,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE,
        .dstDevice = d_params,
        .dstPitch = params_size,
        .WidthInBytes = params_size,
        .Height = 1,
        .Depth = 1,
    };
    checkError(cuGraphAddMemcpyNode(
        &params_copy, graph, nullptr, 0, &params_params, context));

    CUgraphNode accum_clear;
    CUDA_MEMSET_NODE_PARAMS accum_memset {
        .dst = d_accum,
        .pitch = pitch,
        .value = 0,
        .elementSize = 4,
        .width = static_cast<size_t>(copy_width),
        .height = accum_rows,
    };
    checkError(cuGraphAddMemsetNode(
        &accum_clear, graph, nullptr, 0, &accum_memset, context));

    CUgraphNode previous_group {};
    for (const auto & group : groups) {
        CUgraphNode previous = previous_group;
        for (int center = 0; center < centers; ++center) {
            CUgraphNode scratch_clear;
            CUgraphNode initial_dependencies[] { source_copy, params_copy, accum_clear };
            const CUgraphNode * dependencies = previous ? &previous : initial_dependencies;
            const size_t dependency_count = previous ? 1 : std::size(initial_dependencies);
            CUDA_MEMSET_NODE_PARAMS scratch_memset {
                .dst = d_scratch,
                .pitch = pitch,
                .value = 0,
                .elementSize = 4,
                .width = static_cast<size_t>(group.width),
                .height = static_cast<size_t>(group.planes) * temporal_width * 2 * group.height,
            };
            checkError(cuGraphAddMemsetNode(
                &scratch_clear, graph, dependencies, dependency_count,
                &scratch_memset, context));

            CUdeviceptr center_source = d_src + group.source_row * stride * sizeof(float);
            int source_temporal_width = source_width;
            CUdeviceptr params = d_params;
            void * kernel_args[] {
                &d_scratch, &center_source,
                &source_temporal_width, &params, &center
            };
            const int center_block_step = group.block_step;
            CUgraphNode center_node;
            CUDA_KERNEL_NODE_PARAMS kernel_params {
                .func = group.bm3d,
                .gridDimX = static_cast<unsigned int>((group.width +
                    (4 * center_block_step - 1)) / (4 * center_block_step)),
                .gridDimY = static_cast<unsigned int>(
                    (group.height + (center_block_step - 1)) / center_block_step),
                .gridDimZ = 1,
                .blockDimX = 32,
                .blockDimY = 1,
                .blockDimZ = 1,
                .sharedMemBytes = 0,
                .kernelParams = kernel_args,
            };
            checkError(cuGraphAddKernelNode(
                &center_node, graph, &scratch_clear, 1, &kernel_params));

            CUgraphNode scatter_node;
            CUdeviceptr group_accum = d_accum + group.accum_row * stride * sizeof(float);
            int group_planes = group.planes;
            int center_width = group.width;
            int center_height = group.height;
            int center_stride = stride;
            int center_radius = radius;
            void * scatter_args[] {
                &group_accum, &d_scratch, &d_params,
                &center_width, &center_height, &center_stride,
                &group_planes, &center_radius, &chunk_size, &center
            };
            CUDA_KERNEL_NODE_PARAMS scatter_params {
                .func = nullptr,
                .gridDimX = static_cast<unsigned int>((group.width + 255) / 256),
                .gridDimY = static_cast<unsigned int>(group.height),
                .gridDimZ = static_cast<unsigned int>(group.planes),
                .blockDimX = 256,
                .blockDimY = 1,
                .blockDimZ = 1,
                .sharedMemBytes = 0,
                .kernelParams = scatter_args,
            };
            scatter_params.func = group.scatter;
            checkError(cuGraphAddKernelNode(
                &scatter_node, graph, &center_node, 1, &scatter_params));
            previous = scatter_node;
        }

        int normalize_width = group.width;
        int normalize_height = group.height;
        int normalize_stride = stride;
        int normalize_planes = group.planes;
        int normalize_outputs = chunk_size;
        CUdeviceptr group_accum = d_accum + group.accum_row * stride * sizeof(float);
        void * normalize_args[] {
            &group_accum, &normalize_width, &normalize_height, &normalize_stride,
            &normalize_planes, &normalize_outputs
        };
        CUgraphNode normalize_node;
        CUDA_KERNEL_NODE_PARAMS normalize_params {
            .func = group.normalize,
            .gridDimX = static_cast<unsigned int>((group.width + 255) / 256),
            .gridDimY = static_cast<unsigned int>(group.height),
            .gridDimZ = static_cast<unsigned int>(chunk_size * group.planes),
            .blockDimX = 256,
            .blockDimY = 1,
            .blockDimZ = 1,
            .sharedMemBytes = 0,
            .kernelParams = normalize_args,
        };
        checkError(cuGraphAddKernelNode(
            &normalize_node, graph, &previous, 1, &normalize_params));
        previous_group = normalize_node;

        CUgraphNode dependencies[] { normalize_node };
        for (int output = 0; output < chunk_size; ++output) {
            for (int plane = 0; plane < group.planes; ++plane) {
                const size_t row = group.accum_row +
                    (static_cast<size_t>(output) * group.planes + plane) * 2 * group.height;
                CUDA_MEMCPY3D output_params {
                    .srcMemoryType = CU_MEMORYTYPE_DEVICE,
                    .srcDevice = d_accum + row * stride * sizeof(float),
                    .srcPitch = pitch,
                    .dstMemoryType = CU_MEMORYTYPE_HOST,
                    .dstHost = reinterpret_cast<char *>(h_output) + row * stride * sizeof(float),
                    .dstPitch = pitch,
                    .WidthInBytes = static_cast<size_t>(group.width) * sizeof(float),
                    .Height = static_cast<size_t>(group.height),
                    .Depth = 1,
                };
                CUgraphNode output_copy;
                checkError(cuGraphAddMemcpyNode(
                    &output_copy, graph, dependencies, 1, &output_params, context));
            }
        }
    }

    CUgraphExec graphexec;
#if CUDA_VERSION >= 12000
    checkError(cuGraphInstantiate(&graphexec, graph, 0));
#else
    checkError(cuGraphInstantiate(&graphexec, graph, nullptr, nullptr, 0));
#endif
    return graphexec;
}

