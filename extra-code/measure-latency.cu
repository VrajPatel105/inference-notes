// latency.cu
// Build: nvcc -O3 -arch=sm_XX latency.cu -o latency   (XX = compute capability, e.g. 120 for RTX 50-series)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){\
  printf("CUDA error %s @%d\n", cudaGetErrorString(e), __LINE__); exit(1);}}while(0)

constexpr int ITERS = 4096;

// ---------- Register proxy: dependent FMA chain ----------
__global__ void reg_kernel(float *out, long long *cyc, float a, float b, int n)
{
    float x = a;
    long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < n; i++) {
        x = fmaf(x, b, a); x = fmaf(x, b, a);
        x = fmaf(x, b, a); x = fmaf(x, b, a);
    }
    long long t1 = clock64();
    *out = x;
    *cyc = t1 - t0;
}

// ---------- Shared memory pointer chase ----------
__global__ void chase_shared(unsigned iters, long long *cycles, unsigned *sink)
{
    __shared__ unsigned s[1024];
    for (int i = 0; i < 1024; i++) s[i] = (i + 33) % 1024;
    __syncthreads();

    unsigned j = 0;
    for (unsigned i = 0; i < 256; i++) j = s[j];

    long long t0 = clock64();
    for (unsigned i = 0; i < iters; i++) j = s[j];
    long long t1 = clock64();

    *cycles = t1 - t0;
    *sink = j;
}

// ---------- Global memory pointer chase ----------
// MODE 0: default load (L1 can hit). MODE 1: __ldcg (bypass L1, L2 only).
template<int MODE>
__global__ void chase_global(const unsigned *arr, unsigned start, unsigned iters,
                             long long *cycles, unsigned *sink)
{
    unsigned j = start;
    for (unsigned i = 0; i < iters; i++)
        j = (MODE == 0) ? arr[j] : __ldcg(&arr[j]);

    long long t0 = clock64();
    for (unsigned i = 0; i < iters; i++)
        j = (MODE == 0) ? arr[j] : __ldcg(&arr[j]);
    long long t1 = clock64();

    *cycles = t1 - t0;
    *sink = j;
}

double run_global(size_t bytes, int strideBytes, bool bypassL1)
{
    size_t n = bytes / sizeof(unsigned);
    size_t stride = strideBytes / sizeof(unsigned);
    std::vector<unsigned> h(n);
    for (size_t i = 0; i < n; i++) h[i] = (unsigned)((i + stride) % n);

    unsigned *d; long long *dc; unsigned *ds;
    CHECK(cudaMalloc(&d, bytes));
    CHECK(cudaMalloc(&dc, sizeof(long long)));
    CHECK(cudaMalloc(&ds, sizeof(unsigned)));
    CHECK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));

    if (bypassL1) chase_global<1><<<1,1>>>(d, 0, ITERS, dc, ds);
    else          chase_global<0><<<1,1>>>(d, 0, ITERS, dc, ds);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    long long c;
    CHECK(cudaMemcpy(&c, dc, sizeof(c), cudaMemcpyDeviceToHost));
    cudaFree(d); cudaFree(dc); cudaFree(ds);
    return (double)c / ITERS;
}

int main()
{
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s | L2: %d KB | SMs: %d\n\n", p.name, p.l2CacheSize / 1024, p.multiProcessorCount);

    // Register proxy
    {
        float *o; long long *c;
        CHECK(cudaMalloc(&o, sizeof(float)));
        CHECK(cudaMalloc(&c, sizeof(long long)));
        int n = 100000;
        reg_kernel<<<1,1>>>(o, c, 1.0001f, 0.9999f, n);   // warm-up
        reg_kernel<<<1,1>>>(o, c, 1.0001f, 0.9999f, n);
        CHECK(cudaDeviceSynchronize());
        long long h;
        CHECK(cudaMemcpy(&h, c, sizeof(h), cudaMemcpyDeviceToHost));
        printf("Register (dependent FMA): %.2f cycles/instr\n", (double)h / ((double)n * 4));
        cudaFree(o); cudaFree(c);
    }

    // Shared memory
    {
        long long *dc; unsigned *ds;
        CHECK(cudaMalloc(&dc, sizeof(long long)));
        CHECK(cudaMalloc(&ds, sizeof(unsigned)));
        chase_shared<<<1,1>>>(ITERS, dc, ds);
        CHECK(cudaDeviceSynchronize());
        long long c;
        CHECK(cudaMemcpy(&c, dc, sizeof(c), cudaMemcpyDeviceToHost));
        printf("Shared memory:            %.1f cycles/load\n\n", (double)c / ITERS);
        cudaFree(dc); cudaFree(ds);
    }

    // Global memory sweep
    const int STRIDE = 128;
    printf("%-12s %-18s %-18s\n", "Size", "default (L1 on)", "__ldcg (L1 off)");
    for (size_t kb = 4; kb <= 512 * 1024; kb *= 2) {
        size_t bytes = kb * 1024;
        double a = run_global(bytes, STRIDE, false);
        double b = run_global(bytes, STRIDE, true);
        if (kb < 1024) printf("%-9zu KB %-18.1f %-18.1f\n", kb, a, b);
        else           printf("%-9zu MB %-18.1f %-18.1f\n", kb / 1024, a, b);
    }
    return 0;
}

// output 
// raj@Vraj:/mnt/c/dev/projects/inference-notes$ nvcc extra-code/measure-latency.cu -o build/latency && ./build/latency
// GPU: NVIDIA GeForce RTX 5080 Laptop GPU | L2: 49152 KB | SMs: 60

// Register (dependent FMA): 6.00 cycles/instr
// Shared memory:            34.0 cycles/load

// Size         default (L1 on)    __ldcg (L1 off)   
// 4         KB 44.1               352.7             
// 8         KB 44.1               342.3             
// 16        KB 44.1               342.3             
// 32        KB 44.1               342.4             
// 64        KB 44.1               342.1             
// 128       KB 341.8              341.8             
// 256       KB 341.7              341.7             
// 512       KB 341.6              341.6             
// 1         MB 341.2              341.2             
// 2         MB 340.8              340.8             
// 4         MB 340.7              340.6             
// 8         MB 340.6              340.7             
// 16        MB 340.5              340.5             
// 32        MB 935.1              941.4             
// 64        MB 970.1              957.0             
// 128       MB 970.3              969.8             
// 256       MB 969.7              966.9             
// 512       MB 968.9              957.5             