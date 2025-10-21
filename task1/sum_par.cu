#include <stdio.h>
#include <cuda_runtime.h>

#define N 100000000
#define BLOCK_SIZE 256

__global__ void gpu_parallel_sum(float *arr, float *result, int size) {
    __shared__ float s_data[BLOCK_SIZE];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s_data[tid] = (i < size) ? arr[i] : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_data[tid] += s_data[tid + s];
        __syncthreads();
    }
    if (tid == 0) result[blockIdx.x] = s_data[0];
}

int main() {
    float *h_arr = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h_arr[i] = 1.0f;

    float *d_arr, *d_partial_sums;
    cudaMalloc(&d_arr, N * sizeof(float));
    cudaMalloc(&d_partial_sums, ((N + BLOCK_SIZE - 1) / BLOCK_SIZE) * sizeof(float));
    cudaMemcpy(d_arr, h_arr, N * sizeof(float), cudaMemcpyHostToDevice);

    // Точный замер времени работы ядра
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    
    gpu_parallel_sum<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_arr, d_partial_sums, N);
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Вывод времени в секундах (для парсинга в скрипте)
    printf("TIME: %.6f\n", milliseconds / 1000.0f);

    // Освобождение памяти
    free(h_arr);
    cudaFree(d_arr);
    cudaFree(d_partial_sums);
    return 0;
}