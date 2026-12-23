// this is just ai written code for me to find out my hardware's peak flops... for diffeernt data types.

// Peak math throughput for an RTX 50-series GPU (sm_120).
//   nvcc -O3 -arch=sm_120 peak-flops.cu -o peak-flops -lcublas && ./peak-flops
//
// Section 1: register-only loops. No memory traffic, so this is the raw math ceiling.
// Section 2: cuBLAS GEMM, i.e. how much of that ceiling a real matmul reaches.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace nvcuda;

// Without -arch=sm_120 you measure code generated for an older GPU.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
#error "Compile with -arch=sm_120"
#endif

#define CK(x) do{cudaError_t e_=(x); if(e_!=cudaSuccess){printf("CUDA %s @%d\n",cudaGetErrorString(e_),__LINE__);exit(1);}}while(0)
#define CB(x) do{cublasStatus_t s_=(x); if(s_!=CUBLAS_STATUS_SUCCESS){printf("cuBLAS err %d @%d\n",(int)s_,__LINE__);exit(1);}}while(0)

constexpr int THREADS = 256;        // 8 warps per block
constexpr int BLOCKS_PER_SM = 8;    // 2048 threads per SM, so every block is resident at once
constexpr int ACC = 4;              // independent accumulators, hides instruction latency

// First start and last finish seen on SM 0, in SM clock cycles.
struct Span { unsigned long long start, end; };

__device__ __forceinline__ unsigned smid() {
    unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id)); return id;
}

// ---------- one native tensor-core instruction each ----------

struct Fp16AccFp16 {                // m16n8k16, FP16 accumulate
    static constexpr double ops = 2.0 * 16 * 8 * 16;
    static constexpr int INNER = 1 << 14, C = 2;
    __device__ static void mma(unsigned* c, const unsigned* a, const unsigned* b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
            "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
            : "+r"(c[0]), "+r"(c[1])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};

struct Fp16AccFp32 {                // m16n8k16, FP32 accumulate
    static constexpr double ops = 2.0 * 16 * 8 * 16;
    static constexpr int INNER = 1 << 14, C = 4;
    __device__ static void mma(unsigned* c, const unsigned* a, const unsigned* b) {
        float* f = reinterpret_cast<float*>(c);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};

struct Int8 {                       // m16n8k32, INT32 accumulate
    static constexpr double ops = 2.0 * 16 * 8 * 32;
    static constexpr int INNER = 1 << 14, C = 4;
    __device__ static void mma(unsigned* c, const unsigned* a, const unsigned* b) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
};

__device__ __forceinline__ void span_begin(Span* s) {
    if (smid() == 0) atomicMin(&s->start, (unsigned long long)clock64());
}
__device__ __forceinline__ void span_end(Span* s) {
    if (smid() == 0) atomicMax(&s->end, (unsigned long long)clock64());
}

template <class Op>
__global__ void mma_kernel(const unsigned* in, unsigned* out, Span* span) {
    unsigned a[4], b[2], c[ACC][Op::C];
    for (int i = 0; i < 4; i++) a[i] = in[i];
    for (int i = 0; i < 2; i++) b[i] = in[4 + i];
    for (int k = 0; k < ACC; k++) for (int j = 0; j < Op::C; j++) c[k][j] = 0;
    __syncthreads();
    span_begin(span);
    #pragma unroll 1                     // stop the compiler expanding thousands of iterations
    for (int i = 0; i < Op::INNER; i++) {
        Op::mma(c[0], a, b); Op::mma(c[1], a, b);
        Op::mma(c[2], a, b); Op::mma(c[3], a, b);
    }
    __syncthreads();
    span_end(span);
    unsigned s = 0;
    for (int k = 0; k < ACC; k++) for (int j = 0; j < Op::C; j++) s ^= c[k][j];
    if (in[6]) out[threadIdx.x] = s;     // in[6] is 0 at run time; keeps the results live
}

// INT4 through WMMA. sm_120 has no INT4 MMA: the compiler unpacks to INT8 in software.
constexpr int INT4_INNER = 1 << 12;
__global__ void int4_wmma_kernel(const unsigned* in, unsigned* out, Span* span) {
    wmma::fragment<wmma::matrix_a, 8, 8, 32, wmma::experimental::precision::s4, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 8, 8, 32, wmma::experimental::precision::s4, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 8, 8, 32, int> c[ACC];
    wmma::load_matrix_sync(a, (const char*)(in + 8), 32);
    wmma::load_matrix_sync(b, (const char*)(in + 8), 32);
    for (int k = 0; k < ACC; k++) wmma::fill_fragment(c[k], 0);
    __syncthreads();
    span_begin(span);
    #pragma unroll 1
    for (int i = 0; i < INT4_INNER; i++) {
        wmma::mma_sync(c[0], a, b, c[0]); wmma::mma_sync(c[1], a, b, c[1]);
        wmma::mma_sync(c[2], a, b, c[2]); wmma::mma_sync(c[3], a, b, c[3]);
    }
    __syncthreads();
    span_end(span);
    int s = 0;
    for (int k = 0; k < ACC; k++) for (int j = 0; j < c[k].num_elements; j++) s ^= c[k].x[j];
    if (in[6]) out[threadIdx.x] = s;
}

// FP32 fused multiply-add on the ordinary CUDA cores.
// 8 accumulators x 16 repeats = 128 FMAs per loop pass, so loop overhead stays around 2%.
constexpr int FMA_INNER = 1 << 12, FMA_REP = 16, FMA_ACC = 8;
__global__ void fma_kernel(const unsigned* in, unsigned* out, Span* span) {
    float x = 0.5f + in[6], y = 1.0f + in[6], r[FMA_ACC];
    for (int k = 0; k < FMA_ACC; k++) r[k] = threadIdx.x + k;
    __syncthreads();
    span_begin(span);
    #pragma unroll 1
    for (int i = 0; i < FMA_INNER; i++) {
        #pragma unroll
        for (int j = 0; j < FMA_REP; j++) {
            #pragma unroll
            for (int k = 0; k < FMA_ACC; k++) r[k] = fmaf(r[k], x, y);
        }
    }
    __syncthreads();
    span_end(span);
    float s = 0;
    for (int k = 0; k < FMA_ACC; k++) s += r[k];
    if (in[6]) out[threadIdx.x] = __float_as_uint(s);
}

__global__ void fill_h(__half* p, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = __float2half(0.01f * (i % 7));
}
__global__ void fill_f(float* p, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.01f * (i % 7);
}

// Median time of one launch, in ms.
template <class F>
double median_ms(F f, int warmup, int iters) {
    for (int i = 0; i < warmup; i++) f();
    std::vector<cudaEvent_t> ev(iters + 1);
    for (auto& e : ev) CK(cudaEventCreate(&e));
    CK(cudaEventRecord(ev[0]));
    for (int i = 0; i < iters; i++) { f(); CK(cudaEventRecord(ev[i + 1])); }
    CK(cudaDeviceSynchronize());
    std::vector<float> t(iters);
    for (int i = 0; i < iters; i++) CK(cudaEventElapsedTime(&t[i], ev[i], ev[i + 1]));
    for (auto& e : ev) CK(cudaEventDestroy(e));
    std::sort(t.begin(), t.end());
    return t[iters / 2];
}

int g_sms;
unsigned *g_in, *g_out;
Span* g_span;

// total_ops: operations in one launch. spec: ops per clock per SM the hardware should do (0 = none).
template <class F>
double report(const char* name, F launch, double total_ops, double spec) {
    double ms = median_ms(launch, 3, 15);
    // One separate launch to read the clock the GPU is really running at under this load.
    Span s{~0ull, 0};
    CK(cudaMemcpy(g_span, &s, sizeof s, cudaMemcpyHostToDevice));
    double one = median_ms(launch, 0, 1);
    CK(cudaMemcpy(&s, g_span, sizeof s, cudaMemcpyDeviceToHost));
    double cycles = double(s.end - s.start);
    double ghz = cycles / (one * 1e6);
    double per_clk = total_ops / g_sms / cycles;
    double t = total_ops / (ms * 1e-3) / 1e12;
    printf("%-28s %8.1f %8.2f %10.0f", name, t, ghz, per_clk);
    if (spec > 0) printf(" %8.0f %6.0f%%\n", spec, 100 * per_clk / spec);
    else          printf(" %8s %7s\n", "-", "-");
    return t;
}

template <class Op>
double report_mma(const char* name, double spec) {
    int blocks = g_sms * BLOCKS_PER_SM;
    double ops = (double)blocks * (THREADS / 32) * Op::INNER * ACC * Op::ops;
    return report(name, [=] { mma_kernel<Op><<<blocks, THREADS>>>(g_in, g_out, g_span); }, ops, spec);
}

int main() {
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    int khz; CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    printf("%s, %d SMs, max clock %.2f GHz\n\n", prop.name, g_sms, khz / 1e6);

    unsigned in[16];
    for (auto& v : in) v = 0x11111111;   // small valid value in every format used here
    in[6] = 0;                           // run-time zero, see the kernels
    CK(cudaMalloc(&g_in, 256)); CK(cudaMemset(g_in, 0x11, 256));
    CK(cudaMemcpy(g_in, in, sizeof in, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&g_out, THREADS * 4)); CK(cudaMalloc(&g_span, sizeof(Span)));

    const int blocks = g_sms * BLOCKS_PER_SM;
    const double warps = (double)blocks * THREADS / 32;

    printf("Register-only peak           T(FL)OPS      GHz  ops/clk/SM  spec   of spec\n");
    double p32 = report("FP32 FMA", [=] { fma_kernel<<<blocks, THREADS>>>(g_in, g_out, g_span); },
                        2.0 * blocks * THREADS * FMA_INNER * FMA_REP * FMA_ACC, 256);
    double p16 = report_mma<Fp16AccFp16>("FP16 tensor, FP16 acc", 1024);
    report_mma<Fp16AccFp32>("FP16 tensor, FP32 acc", 512);
    report_mma<Int8>("INT8 tensor", 2048);
    report("INT4 WMMA (emulated)", [=] { int4_wmma_kernel<<<blocks, THREADS>>>(g_in, g_out, g_span); },
           warps * INT4_INNER * ACC * 2.0 * 8 * 8 * 32, 0);
    CK(cudaGetLastError());

    const int n = 8192;
    const size_t nn = (size_t)n * n;
    const double flops = 2.0 * n * n * n;
    cublasHandle_t h; CB(cublasCreate(&h));
    printf("\ncuBLAS GEMM, n = %d          TFLOPS       ms   of peak above\n", n);
    {
        float *A, *B, *C, one = 1.f, zero = 0.f;
        CK(cudaMalloc(&A, 4 * nn)); CK(cudaMalloc(&B, 4 * nn)); CK(cudaMalloc(&C, 4 * nn));
        fill_f<<<(nn + 255) / 256, 256>>>(A, nn); fill_f<<<(nn + 255) / 256, 256>>>(B, nn);
        double ms = median_ms([&] { CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, n, B, n, &zero, C, n)); }, 3, 20);
        double t = flops / (ms * 1e-3) / 1e12;
        printf("%-28s %8.1f %8.2f %8.0f%%\n", "FP32 SGEMM", t, ms, 100 * t / p32);
        CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
    }
    {
        __half *A, *B, *C, one = __float2half(1.f), zero = __float2half(0.f);
        CK(cudaMalloc(&A, 2 * nn)); CK(cudaMalloc(&B, 2 * nn)); CK(cudaMalloc(&C, 2 * nn));
        fill_h<<<(nn + 255) / 256, 256>>>(A, nn); fill_h<<<(nn + 255) / 256, 256>>>(B, nn);
        double ms = median_ms([&] { CB(cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, A, n, B, n, &zero, C, n)); }, 5, 50);
        double t = flops / (ms * 1e-3) / 1e12;
        printf("%-28s %8.1f %8.2f %8.0f%%\n", "FP16 HGEMM", t, ms, 100 * t / p16);
        CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
    }
    CK(cudaGetLastError());
    CB(cublasDestroy(h));
    return 0;
}


// output 

// sys     0m0.308s
// NVIDIA GeForce RTX 5080 Laptop GPU, 60 SMs, max clock 1.50 GHz

// Register-only peak           T(FL)OPS      GHz  ops/clk/SM  spec   of spec
// FP32 FMA                         42.2     2.81        250      256     98%
// FP16 tensor, FP16 acc           173.3     2.82       1023     1024    100%
// FP16 tensor, FP32 acc            86.8     2.83        512      512    100%
// INT8 tensor                     340.6     2.81       2012     2048     98%
// INT4 WMMA (emulated)             24.7     2.80        147        -       -

// cuBLAS GEMM, n = 8192          TFLOPS       ms   of peak above
// FP32 SGEMM                       25.4    43.28       60%
// FP16 HGEMM                      134.6     8.17       78%
// vraj@Vraj:/mnt/c/dev/projects/inference-notes$ 