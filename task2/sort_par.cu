#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 100000000
#define BLOCK_SIZE 256

// Bitonic Sort на GPU
__global__ void bitonic_sort(float *arr, int size) {
    __shared__ float s_data[BLOCK_SIZE];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < size) s_data[tid] = arr[i];
    __syncthreads();

    for (int k = 2; k <= BLOCK_SIZE; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                if ((tid & k) == 0) {
                    if (s_data[tid] > s_data[ixj]) {
                        float tmp = s_data[tid];
                        s_data[tid] = s_data[ixj];
                        s_data[ixj] = tmp;
                    }
                } else {
                    if (s_data[tid] < s_data[ixj]) {
                        float tmp = s_data[tid];
                        s_data[tid] = s_data[ixj];
                        s_data[ixj] = tmp;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (i < size) arr[i] = s_data[tid];
}

int main() {
    float *h_arr = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) h_arr[i] = rand() / (float)RAND_MAX;

    float *d_arr;
    cudaMalloc(&d_arr, N * sizeof(float));
    cudaMemcpy(d_arr, h_arr, N * sizeof(float), cudaMemcpyHostToDevice);

    // Замер времени
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    bitonic_sort<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_arr, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("GPU Bitonic Sort Time: %.3f ms\n", milliseconds);

    cudaFree(d_arr);
    free(h_arr);
    return 0;
}