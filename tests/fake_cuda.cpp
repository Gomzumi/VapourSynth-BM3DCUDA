// Fake CUDA runtime for GPU-less testing of the AviSynth glue.
// get_graphexec() returns a "graph" that runs the CPU BM3D kernels on the
// staged host buffer, producing the same layout the CUDA kernels produce.
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <variant>
#include <array>
#include "../cpu_source/kernel.hpp"

struct RollingSpec;
struct CUgraphExec_st {
    RollingSpec * rolling = nullptr;
    float * h_res; int width, height, stride;
    float sigma; int block_step, bm_range, radius, ps_num, ps_range;
    bool chroma; float sigma_u, sigma_v; bool final_;
};

extern "C" {
cudaError_t cudaGetDeviceCount(int * c) { *c = 1; return cudaSuccess; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
cudaError_t cudaMallocPitch(void ** p, size_t * pitch, size_t w, size_t h) {
    *pitch = (w + 255) / 256 * 256; *p = aligned_alloc(256, *pitch * h + 256); return cudaSuccess; }
cudaError_t cudaMalloc(void ** p, size_t s) { *p = aligned_alloc(256, (s + 255) / 256 * 256 + 256); return cudaSuccess; }
cudaError_t cudaMallocHost(void ** p, size_t s) { *p = aligned_alloc(256, (s + 255) / 256 * 256 + 256); return cudaSuccess; }
cudaError_t cudaHostAlloc(void ** p, size_t s, unsigned) { *p = aligned_alloc(256, (s + 255) / 256 * 256 + 256); return cudaSuccess; }
cudaError_t cudaFree(void * p) { free(p); return cudaSuccess; }
cudaError_t cudaFreeHost(void * p) { free(p); return cudaSuccess; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t * s, unsigned) { *s = (cudaStream_t) new int; return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t s) { delete (int *) s; return cudaSuccess; }
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t g) { delete g; return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
const char * cudaGetErrorString(cudaError_t) { return "fake error"; }

cudaError_t rolling_launch(RollingSpec * r);
cudaError_t cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t) {
    if (g->rolling) return rolling_launch(g->rolling);
    const int np = g->chroma ? 3 : 1, tw = 2 * g->radius + 1, h = g->height, st = g->stride;
    const size_t plane_in = (size_t) tw * h * st;
    std::vector<float> in((g->final_ ? 2 : 1) * np * plane_in);
    memcpy(in.data(), g->h_res, in.size() * 4);
    const float * src_base = in.data() + (g->final_ ? np * plane_in : 0);
    const float * ref_base = in.data();
    std::vector<const float *> srcps, refps;
    for (int p = 0; p < np; ++p) for (int t = 0; t < tw; ++t) {
        srcps.push_back(src_base + p * plane_in + (size_t) t * h * st);
        refps.push_back(ref_base + p * plane_in + (size_t) t * h * st);
    }
    const size_t plane_out = (size_t) 2 * tw * h * st;
    memset(g->h_res, 0, np * plane_out * 4);
    float * buffer = (float *) aligned_alloc(64, (size_t) st * h * 2 * np * 4 + 64);
    memset(buffer, 0, (size_t) st * h * 2 * np * 4);
    auto go = [&](auto chroma_tag) {
        constexpr bool chroma = decltype(chroma_tag)::value;
        std::array<float * VS_RESTRICT, num_planes(chroma)> dstps;
        std::array<float, num_planes(chroma)> sigma;
        for (int p = 0; p < np; ++p) dstps[p] = g->h_res + p * plane_out;
        sigma[0] = g->sigma; if constexpr (chroma) { sigma[1] = g->sigma_u; sigma[2] = g->sigma_v; }
        auto f = [&](auto temporal_tag, auto final_tag) {
            constexpr bool temporal = decltype(temporal_tag)::value, fin = decltype(final_tag)::value;
            bm3d<temporal, chroma, fin>(dstps, st, srcps.data(),
                [&]{ if constexpr (fin) return refps.data(); else return nullptr; }(),
                g->width, h, sigma, g->block_step, g->bm_range, g->radius, g->ps_num, g->ps_range,
                [&]{ if constexpr (temporal) return nullptr; else return buffer; }());
        };
        using T = std::true_type; using F = std::false_type;
        if (g->radius) { if (g->final_) f(T{}, T{}); else f(T{}, F{}); }
        else { if (g->final_) f(F{}, T{}); else f(F{}, F{}); }
    };
    if (g->chroma) go(std::true_type{}); else go(std::false_type{});
    _mm_sfence();
    if (g->radius == 0) {   // present the aggregated result as wdst / weight(=1)
        for (int p = 0; p < np; ++p)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < st; ++x) g->h_res[p * plane_out + (size_t)(h + y) * st + x] = 1.0f;
    }
    free(buffer);
    return cudaSuccess;
}
} // extern "C"

cudaGraphExec_t get_graphexec(
    float *, float *, float * h_res, int width, int height, int stride,
    float sigma, int block_step, int bm_range, int radius, int ps_num, int ps_range,
    bool chroma, float sigma_u, float sigma_v, bool final_, float) noexcept {
    return new CUgraphExec_st { nullptr, h_res, width, height, stride, sigma, block_step, bm_range,
        radius, ps_num, ps_range, chroma, sigma_u, sigma_v, final_ };
}


struct RollingGroup { int first_plane, planes, width, height; size_t source_row, accum_row; };
struct RollingSpec {
    float * h_src; float * h_output; int * h_params; int stride;
    float sigma[3]; int block_step[3], bm_range[3], ps_num[3], ps_range[3];
    int radius, chunk_size, process_mask; bool chroma, final_;
    std::vector<RollingGroup> groups;
};

template <bool chroma, bool fin>
static void run_center(RollingSpec * r, const RollingGroup & g, float * scratch, int center) {
    const int R = r->radius, tw = 2 * R + 1, st = r->stride, h = g.height;
    const int sw = r->chunk_size + 4 * R;
    const size_t img = (size_t) h * st, plane_stride = (size_t) sw * img;
    const int valid = r->h_params[0], L = r->h_params[1 + center];
    const float * base = r->h_src + g.source_row * st;
    const size_t clip_stride = (size_t) g.planes * plane_stride;
    std::vector<const float *> srcps, refps;
    for (int p = 0; p < g.planes; ++p) for (int t = 0; t < tw; ++t) {
        const int idx = std::min(std::max(L - R + t, 0), valid - 1);
        const float * first = base + p * plane_stride + (size_t) idx * img;
        if (fin) { refps.push_back(first); srcps.push_back(first + clip_stride); }
        else srcps.push_back(first);
    }
    const int plane = g.first_plane;
    std::array<float * VS_RESTRICT, num_planes(chroma)> dstps;
    std::array<float, num_planes(chroma)> sigma;
    for (int p = 0; p < g.planes; ++p) dstps[p] = scratch + (size_t) p * tw * 2 * img;
    sigma[0] = r->sigma[plane]; if constexpr (chroma) { sigma[1] = r->sigma[1]; sigma[2] = r->sigma[2]; }
    bm3d<true, chroma, fin>(dstps, st, srcps.data(),
        [&]{ if constexpr (fin) return refps.data(); else return nullptr; }(),
        g.width, h, sigma, r->block_step[plane], r->bm_range[plane], R,
        r->ps_num[plane], r->ps_range[plane], nullptr);
}

extern "C" cudaError_t rolling_launch(RollingSpec * r) {
    const int R = r->radius, tw = 2 * R + 1, st = r->stride, chunk = r->chunk_size;
    const int centers = chunk + 2 * R;
    for (const auto & g : r->groups) {
        const size_t img = (size_t) g.height * st;
        std::vector<float> accum((size_t) chunk * g.planes * 2 * img, 0.0f);
        std::vector<float> scratch((size_t) g.planes * tw * 2 * img);
        for (int c = 0; c < centers; ++c) {
            std::fill(scratch.begin(), scratch.end(), 0.0f);
            if (r->chroma) { if (r->final_) run_center<true, true>(r, g, scratch.data(), c); else run_center<true, false>(r, g, scratch.data(), c); }
            else { if (r->final_) run_center<false, true>(r, g, scratch.data(), c); else run_center<false, false>(r, g, scratch.data(), c); }
            const int src_center = r->h_params[1 + c];
            for (int p = 0; p < g.planes; ++p)
                for (int o = std::max(0, c - 2 * R); o <= std::min(chunk - 1, c); ++o) {
                    const int slice = std::min(std::max(o + 3 * R - src_center, 0), tw - 1);
                    const float * s = scratch.data() + ((size_t) p * tw + slice) * 2 * img;
                    float * a = accum.data() + ((size_t) o * g.planes + p) * 2 * img;
                    for (int y = 0; y < g.height; ++y) for (int x = 0; x < g.width; ++x) {
                        a[y * st + x] += s[y * st + x];
                        a[img + y * st + x] += s[img + y * st + x];
                    }
                }
        }
        for (int o = 0; o < chunk; ++o) for (int p = 0; p < g.planes; ++p) {
            if (!(r->process_mask & (1 << (g.first_plane + p)))) continue;
            float * a = accum.data() + ((size_t) o * g.planes + p) * 2 * img;
            float * out = r->h_output + (g.accum_row + ((size_t) o * g.planes + p) * 2 * g.height) * st;
            for (int y = 0; y < g.height; ++y) for (int x = 0; x < g.width; ++x)
                out[y * st + x] = a[y * st + x] / a[img + y * st + x];
        }
    }
    return cudaSuccess;
}

std::variant<cudaGraphExec_t, std::string> get_rolling_graphexec(
    float *, float *, float *, float * h_src, float * h_output, int *, int * h_params,
    int width, int height, int stride,
    const float sigma[3], const int block_step[3], const int bm_range[3],
    const int ps_num[3], const int ps_range[3],
    int radius, int chunk_size, int process_mask, int video_planes,
    int subsampling_w, int subsampling_h, bool chroma, bool final_, float) {
    auto * r = new RollingSpec {};
    r->h_src = h_src; r->h_output = h_output; r->h_params = h_params; r->stride = stride;
    for (int i = 0; i < 3; ++i) { r->sigma[i] = sigma[i]; r->block_step[i] = block_step[i];
        r->bm_range[i] = bm_range[i]; r->ps_num[i] = ps_num[i]; r->ps_range[i] = ps_range[i]; }
    r->radius = radius; r->chunk_size = chunk_size; r->process_mask = process_mask;
    r->chroma = chroma; r->final_ = final_;
    const int source_width = chunk_size + 4 * radius, clips = final_ ? 2 : 1;
    size_t source_rows = 0, accum_rows = 0;
    if (chroma) r->groups.push_back({0, 3, width, height, 0, 0});
    else for (int plane = 0; plane < video_planes; ++plane) {
        if (!(process_mask & (1 << plane))) continue;
        const int pw = plane ? width >> subsampling_w : width, ph = plane ? height >> subsampling_h : height;
        r->groups.push_back({plane, 1, pw, ph, source_rows, accum_rows});
        source_rows += (size_t) clips * source_width * ph;
        accum_rows += (size_t) chunk_size * 2 * ph;
    }
    auto * g = new CUgraphExec_st {};
    g->rolling = r;
    return g;
}
