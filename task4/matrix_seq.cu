#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define ROWS 10000
#define COLS 10000
#define TOTAL_SIZE (ROWS * COLS)

// Ядра для отдельных операций
__global__ void gpu_2d_add(float* a, float* b, float* result, int rows, int cols) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                int idx = i * cols + j;
                result[idx] = a[idx] + b[idx];
            }
        }
    }
}

__global__ void gpu_2d_sub(float* a, float* b, float* result, int rows, int cols) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                int idx = i * cols + j;
                result[idx] = a[idx] - b[idx];
            }
        }
    }
}

__global__ void gpu_2d_mul(float* a, float* b, float* result, int rows, int cols) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                int idx = i * cols + j;
                result[idx] = a[idx] * b[idx];
            }
        }
    }
}

__global__ void gpu_2d_div(float* a, float* b, float* result, int rows, int cols) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                int idx = i * cols + j;
                result[idx] = a[idx] / b[idx];
            }
        }
    }
}

int main() {
    // Выделение памяти и инициализация
    float *h_a = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_b = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_add = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_sub = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_mul = (float*)malloc(TOTAL_SIZE * sizeof(float));
    float *h_div = (float*)malloc(TOTAL_SIZE * sizeof(float));

    for (int i = 0; i < TOTAL_SIZE; i++) {
        h_a[i] = rand() / (float)RAND_MAX;
        h_b[i] = rand() / (float)RAND_MAX + 0.1f;
    }

    float *d_a, *d_b, *d_add, *d_sub, *d_mul, *d_div;
    cudaMalloc(&d_a, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_b, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_add, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_sub, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_mul, TOTAL_SIZE * sizeof(float));
    cudaMalloc(&d_div, TOTAL_SIZE * sizeof(float));

    cudaMemcpy(d_a, h_a, TOTAL_SIZE * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, TOTAL_SIZE * sizeof(float), cudaMemcpyHostToDevice);

    // Замер времени для каждой операции
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float add_time, sub_time, mul_time, div_time;

    cudaEventRecord(start);
    gpu_2d_add<<<1, 1>>>(d_a, d_b, d_add, ROWS, COLS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&add_time, start, stop);

    cudaEventRecord(start);
    gpu_2d_sub<<<1, 1>>>(d_a, d_b, d_sub, ROWS, COLS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&sub_time, start, stop);

    cudaEventRecord(start);
    gpu_2d_mul<<<1, 1>>>(d_a, d_b, d_mul, ROWS, COLS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&mul_time, start, stop);

    cudaEventRecord(start);
    gpu_2d_div<<<1, 1>>>(d_a, d_b, d_div, ROWS, COLS);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&div_time, start, stop);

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