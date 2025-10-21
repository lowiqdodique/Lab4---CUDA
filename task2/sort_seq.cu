#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <cuda_runtime.h>

#define 100000000

// Функция слияния на устройстве
__device__ void device_merge(float* arr, int left, int mid, int right) {
    int n1 = mid - left + 1;
    int n2 = right - mid;
    
    // Динамическое выделение памяти в device-коде
    extern __shared__ float temp[];
    float* L = temp;
    float* R = temp + n1;
    
    for (int i = 0; i < n1; i++) L[i] = arr[left + i];
    for (int j = 0; j < n2; j++) R[j] = arr[mid + 1 + j];
    
    int i = 0, j = 0, k = left;
    while (i < n1 && j < n2) {
        if (L[i] <= R[j]) arr[k++] = L[i++];
        else arr[k++] = R[j++];
    }
    while (i < n1) arr[k++] = L[i++];
    while (j < n2) arr[k++] = R[j++];
}

// Итеративная сортировка слиянием
__global__ void gpu_merge_sort(float* arr, int size) {
    for (int curr_size = 1; curr_size < size; curr_size *= 2) {
        for (int left_start = 0; left_start < size - 1; left_start += 2 * curr_size) {
            int mid = min(left_start + curr_size - 1, size - 1);
            int right_end = min(left_start + 2 * curr_size - 1, size - 1);
            device_merge(arr, left_start, mid, right_end);
        }
    }
}

int main() {
    float* h_arr = (float*)malloc(N * sizeof(float));
    float* d_arr;
    
    // Инициализация массива случайными значениями
    for (int i = 0; i < N; i++) {
        h_arr[i] = (float)rand() / RAND_MAX;
    }
    
    cudaMalloc(&d_arr, N * sizeof(float));
    cudaMemcpy(d_arr, h_arr, N * sizeof(float), cudaMemcpyHostToDevice);
    
    // Настройка замера времени
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Размер shared memory для слияния
    int shared_mem_size = 2 * (1 << 10) * sizeof(float); // Достаточно для слияния
    
    cudaEventRecord(start);
    gpu_merge_sort<<<1, 1, shared_mem_size>>>(d_arr, N);
    cudaEventRecord(stop);
    
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    printf("GPU Merge Sort Time: %.3f ms\n", milliseconds);
    
    // Проверка результата
    cudaMemcpy(h_arr, d_arr, N * sizeof(float), cudaMemcpyDeviceToHost);
    bool sorted = true;
    for (int i = 1; i < N; i++) {
        if (h_arr[i-1] > h_arr[i]) {
            sorted = false;
            break;
        }
    }
    printf("Array is %s\n", sorted ? "sorted" : "not sorted");
    
    // Освобождение памяти
    free(h_arr);
    cudaFree(d_arr);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    return 0;
}