#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdio>

int main() {
    const int n = 8192, warmup = 10, iters = 100;
    __half *A, *B, *C;
    cudaMalloc(&A, sizeof(__half) * n * n);
    cudaMalloc(&B, sizeof(__half) * n * n);
    cudaMalloc(&C, sizeof(__half) * n * n);
    cudaMemset(A, 0, sizeof(__half) * n * n);
    cudaMemset(B, 0, sizeof(__half) * n * n);

    cublasHandle_t h; cublasCreate(&h);
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    __half alpha = __float2half(1.f), beta = __float2half(0.f);

    for (int i = 0; i < warmup; i++)
        cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, A, n, B, n, &beta, C, n);
    cudaDeviceSynchronize();

    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; i++)
        cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, A, n, B, n, &beta, C, n);
    cudaEventRecord(e);
    cudaEventSynchronize(e);

    float ms; cudaEventElapsedTime(&ms, s, e);
    double sec = ms / 1e3 / iters;
    printf("%.3f ms, %.1f TFLOPS\n", sec * 1e3, 2.0 * n * n * n / sec / 1e12);
}