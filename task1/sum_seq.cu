#include <stdio.h>
#include <cuda_runtime.h>

#define N 100000000

__global__ void gpu_sequential_sum(float *arr, float *result, int size) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { // Только один поток
        float sum = 0.0f;
        for (int i = 0; i < size; i++) {
            sum += arr[i];
        }
        *result = sum;
    }
}

int main() {
    float *h_arr = (float*)malloc(N * sizeof(float));
    float *h_result = (float*)malloc(sizeof(float));
    
    // Инициализация массива
    for (int i = 0; i < N; i++) {
        h_arr[i] = 1.0f; // Для простоты тестирования
    }

    float *d_arr, *d_result;
    cudaMalloc(&d_arr, N * sizeof(float));
    cudaMalloc(&d_result, sizeof(float));

    // Копируем данные на GPU
    cudaMemcpy(d_arr, h_arr, N * sizeof(float), cudaMemcpyHostToDevice);

    // Создаем события CUDA для замера времени
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Замер времени выполнения ядра
    cudaEventRecord(start);
    gpu_sequential_sum<<<1, 1>>>(d_arr, d_result, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop); // Ждем завершения ядра

    // Вычисляем время в миллисекундах
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Копируем результат обратно
    cudaMemcpy(h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost);

    printf("GPU Sequential Sum: %f\n", *h_result);
    printf("Execution Time: %f ms\n", milliseconds);

    // Освобождаем ресурсы
    free(h_arr);
    free(h_result);
    cudaFree(d_arr);
    cudaFree(d_result);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}