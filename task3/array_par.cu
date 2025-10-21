#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 100000000
#define BLOCK_SIZE 256

// Ядра для отдельных операций
__global__ void gpu_add(float *a, float *b, float *result, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) result[i] = a[i] + b[i];
}

__global__ void gpu_sub(float *a, float *b, float *result, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) result[i] = a[i] - b[i];
}

__global__ void gpu_mul(float *a, float *b, float *result, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) result[i] = a[i] * b[i];
}

__global__ void gpu_div(float *a, float *b, float *result, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) result[i] = a[i] / b[i];
}

int main() {
    // Выделение памяти
    float *h_a = (float*)malloc(N * sizeof(float));
    float *h_b = (float*)malloc(N * sizeof(float));
    float *h_add = (float*)malloc(N * sizeof(float));
    float *h_sub = (float*)malloc(N * sizeof(float));
    float *h_mul = (float*)malloc(N * sizeof(float));
    float *h_div = (float*)malloc(N * sizeof(float));

    // Инициализация
    for (int i = 0; i < N; i++) {
        h_a[i] = rand() / (float)RAND_MAX;
        h_b[i] = rand() / (float)RAND_MAX + 0.1f;
    }

    // Память GPU
    float *d_a, *d_b, *d_add, *d_sub, *d_mul, *d_div;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_add, N * sizeof(float));
    cudaMalloc(&d_sub, N * sizeof(float));
    cudaMalloc(&d_mul, N * sizeof(float));
    cudaMalloc(&d_div, N * sizeof(float));

    // Копирование данных
    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);

    // События для замера времени
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float add_time, sub_time, mul_time, div_time;

    // Замер для сложения
    cudaEventRecord(start);
    gpu_add<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_a, d_b, d_add, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&add_time, start, stop);

    // Замер для вычитания
    cudaEventRecord(start);
    gpu_sub<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_a, d_b, d_sub, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&sub_time, start, stop);

    // Замер для умножения
    cudaEventRecord(start);
    gpu_mul<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_a, d_b, d_mul, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&mul_time, start, stop);

    // Замер для деления
    cudaEventRecord(start);
    gpu_div<<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_a, d_b, d_div, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&div_time, start, stop);

    // Вывод результатов
    printf("Operation Times (ms):\n");
    printf("Addition: %.3f\n", add_time);
    printf("Subtraction: %.3f\n", sub_time);
    printf("Multiplication: %.3f\n", mul_time);
    printf("Division: %.3f\n", div_time);
    printf("Total GPU Time: %.3f\n", add_time + sub_time + mul_time + div_time);

    // Освобождение памяти
    free(h_a); free(h_b); free(h_add); free(h_sub); free(h_mul); free(h_div);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_add); cudaFree(d_sub); cudaFree(d_mul); cudaFree(d_div);
    return 0;
}