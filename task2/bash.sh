#!/bin/bash

# Настройки
PROGRAM="./bitonic_sort"  # имя исполняемого файла
NUM_RUNS=100              # количество запусков
OUTPUT_FILE="timings.txt" # файл для сохранения результатов

# Проверка наличия программы
if [ ! -f "$PROGRAM" ]; then
    echo "Ошибка: программа $PROGRAM не найдена!"
    echo "Сначала скомпилируйте код: nvcc bitonic_sort.cu -o bitonic_sort"
    exit 1
fi

# Очистка предыдущих результатов
rm -f $OUTPUT_FILE
echo "Запуск тестирования Bitonic Sort ($NUM_RUNS итераций)..."

# Инициализация переменных
total_time=0
declare -a times_array

# Цикл запусков
for ((i=1; i<=$NUM_RUNS; i++)); do
    # Запуск программы и извлечение времени
    output=$($PROGRAM)
    time_ms=$(echo "$output" | grep "GPU Bitonic Sort Time" | awk '{print $5}')
    
    # Сохранение результата
    echo "Запуск $i: $time_ms ms" >> $OUTPUT_FILE
    times_array[$i]=$time_ms
    
    # Суммирование с помощью awk (вместо bc)
    total_time=$(awk "BEGIN {print $total_time + $time_ms; exit}")
    
    # Прогресс
    echo -n "."
    if (( i % 10 == 0 )); then
        echo " $i/$NUM_RUNS"
    fi
done

# Расчет среднего времени с помощью awk
average_time=$(awk "BEGIN {print $total_time / $NUM_RUNS; exit}")

# Вывод результатов
echo -e "\n\nРезультаты:"
echo "--------------------------------"
printf "Общее время выполнения: %.3f ms\n" $total_time
printf "Среднее время за запуск: %.3f ms\n" $average_time
echo "--------------------------------"
echo "Детальные результаты сохранены в $OUTPUT_FILE"

# Дополнительная статистика
min_time=$(printf "%s\n" "${times_array[@]}" | sort -n | head -1)
max_time=$(printf "%s\n" "${times_array[@]}" | sort -n | tail -1)
echo "Минимальное время: $min_time ms"
echo "Максимальное время: $max_time ms"
echo "--------------------------------"