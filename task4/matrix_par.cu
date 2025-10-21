#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define ROWS 10000
#define COLS 10000
#define TOTAL_SIZE (ROWS * COLS)
#define BLOCK_SIZE 16

__global__ void gpu_2d_add(float* a, float* b, float* result, int rows, int cols) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows && j < cols) {
        int idx = i * cols + j;
        result[idx] = a[idx] + b[idx];
    }
}

// Аналогичные ядра для sub, mul, div (не показаны для краткости)

int main() {
    // Выделение памяти на хосте
    float *h_a = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_b = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_add = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_sub = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_mul = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_div = (float*)malloc(TOTAL_SIZE * sizeof(float));

    // Инициализация данных
    for (int i = 0; i < TOTAL_SIZE; i++) {
        h_a[i] = rand() / (float)RAND_MAX;
        h_b[i] = rand() / (float)RAND_MAX + 0.1f;
    }

    // Выделение памяти на GPU
    float *d_a, *d_b, *d_add, *d_sub, *d_mul, *d_div;
    cudaMalloc(&d_a, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_b, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_add, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_sub, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_mul, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_div, TOTAL_SIZE * sizeof(float));

    // Копирование данных на GPU
    cudaMemcpy(d_a, h_a, TOTAL_SIZE * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, TOTAL_SIZE * sizeof(float), cudaMemcpyHostToDevice);

    // Конфигурация запуска
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((COLS + BLOCK_SIZE - 1) / BLOCK_SIZE, 
              (ROWS + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Замер времени
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float add_time = 0, sub_time = 0, mul_time = 0, div_time = 0;  // Явная инициализация

    // Сложение
    cudaEventRecord(start);
    gpu_2d_add<<<grid, block>>>(d_a, d_b, d_add, ROWS, COLS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&add_time, start, stop);

    // Вычитание (аналогично для mul и div)
    cudaEventRecord(start);
    gpu_2d_sub<<<grid, block>>>(d_a, d_b, d_sub, ROWS, COLS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&sub_time, start, stop);

    // ... (аналогично для умножения и деления)

    printf("Operation Times (ms):\n");
    printf("Addition: %.3f\n", add_time);
    printf("Subtraction: %.3f\n", sub_time);
    printf("Multiplication: %.3f\n", mul_time);
    printf("Division: %.3f\n", div_time);

    // Освобождение памяти
    free(h_a); free(h_b); free(h_add); free(h_sub); free(h_mul); free(h_div);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_add); cudaFree(d_sub); cudaFree(d_mul); cudaFree(d_div);
    return 0;
}