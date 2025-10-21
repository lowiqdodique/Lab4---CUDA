#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 100000000

// Последовательные операции на GPU (1 поток)
__global__ void gpu_sequential_ops(float *a, float *b, float *add, float *sub, float *mul, float *div, int size) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {  // Только 1 поток
        for (int i = 0; i < size; i++) {
            add[i] = a[i] + b[i];
            sub[i] = a[i] - b[i];
            mul[i] = a[i] * b[i];
            div[i] = a[i] / b[i];
        }
    }
}

int main() {
    // Выделение памяти на хосте
    float *h_a = (float*)malloc(N * sizeof(float));
    float *h_b = (float*)malloc(N * sizeof(float));
    float *h_add = (float*)malloc(N * sizeof(float));
    float *h_sub = (float*)malloc(N * sizeof(float));
    float *h_mul = (float*)malloc(N * sizeof(float));
    float *h_div = (float*)malloc(N * sizeof(float));

    // Инициализация данных
    for (int i = 0; i < N; i++) {
        h_a[i] = rand() / (float)RAND_MAX;
        h_b[i] = rand() / (float)RAND_MAX + 0.1f;  // Избегаем деления на 0
    }

    // Выделение памяти на GPU
    float *d_a, *d_b, *d_add, *d_sub, *d_mul, *d_div;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_add, N * sizeof(float));
    cudaMalloc(&d_sub, N * sizeof(float));
    cudaMalloc(&d_mul, N * sizeof(float));
    cudaMalloc(&d_div, N * sizeof(float));

    // Копирование данных на GPU
    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);

    // Замер времени
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Запуск последовательного ядра (1 блок, 1 поток)
    gpu_sequential_ops<<<1, 1>>>(d_a, d_b, d_add, d_sub, d_mul, d_div, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Копирование результатов обратно
    cudaMemcpy(h_add, d_add, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sub, d_sub, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mul, d_mul, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_div, d_div, N * sizeof(float), cudaMemcpyDeviceToHost);

    printf("GPU Sequential Ops Time: %.3f ms\n", milliseconds);

    // Проверка первых 5 элементов (для демонстрации)
    printf("\nFirst 5 results:\n");
    for (int i = 0; i < 5; i++) {
        printf(
            "a=%.2f b=%.2f | add=%.2f sub=%.2f mul=%.2f div=%.2f\n",
            h_a[i], h_b[i], h_add[i], h_sub[i], h_mul[i], h_div[i]
        );
    }

    // Освобождение памяти
    free(h_a); free(h_b); free(h_add); free(h_sub); free(h_mul); free(h_div);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_add); cudaFree(d_sub); cudaFree(d_mul); cudaFree(d_div);
    return 0;
}