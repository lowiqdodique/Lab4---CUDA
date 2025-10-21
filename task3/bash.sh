#!/bin/bash

# Настройки
PROGRAM="./gpu_ops_individual"
NUM_RUNS=100
OUTPUT_FILE="ops_timings.csv"

# Компиляция
echo "Компиляция программы..."
nvcc -O3 -arch=sm_70 gpu_ops_individual.cu -o $PROGRAM || exit 1

# Заголовок CSV
echo "Run,Addition,Subtraction,Multiplication,Division,Total" > $OUTPUT_FILE

# Функция для суммирования float в Bash
sum_float() {
    awk "{sum += \$1} END {printf \"%.3f\", sum}"
}

# Цикл запусков
for ((i=1; i<=$NUM_RUNS; i++)); do
    echo -n "Запуск $i/$NUM_RUNS..."
    
    output=$($PROGRAM)
    
    # Извлечение времен из вывода
    add=$(echo "$output" | grep "Addition" | awk '{print $2}')
    sub=$(echo "$output" | grep "Subtraction" | awk '{print $2}')
    mul=$(echo "$output" | grep "Multiplication" | awk '{print $2}')
    div=$(echo "$output" | grep "Division" | awk '{print $2}')
    
    # Расчет total через awk
    total=$(awk -v a=$add -v s=$sub -v m=$mul -v d=$div 'BEGIN {printf "%.3f", a + s + m + d}')
    
    # Запись в CSV
    echo "$i,$add,$sub,$mul,$div,$total" >> $OUTPUT_FILE
    echo " завершено (Total: $total ms)"
done

# Статистика через awk
echo -e "\nСредние времена (ms):"
awk -F, '
NR>1 {
    add_sum += $2; sub_sum += $3; mul_sum += $4; div_sum += $5; total_sum += $6;
    count++;
    
    if (NR==2) {
        min_add = max_add = $2;
        min_sub = max_sub = $3;
        min_mul = max_mul = $4;
        min_div = max_div = $5;
    } else {
        if ($2 < min_add) min_add = $2;
        if ($2 > max_add) max_add = $2;
        if ($3 < min_sub) min_sub = $3;
        if ($3 > max_sub) max_sub = $3;
        if ($4 < min_mul) min_mul = $4;
        if ($4 > max_mul) max_mul = $4;
        if ($5 < min_div) min_div = $5;
        if ($5 > max_div) max_div = $5;
    }
}
END {
    printf "%-15s %-10s %-10s %-10s\n", "Operation", "Average", "Min", "Max";
    printf "%-15s %-10.3f %-10.3f %-10.3f\n", "Addition", add_sum/count, min_add, max_add;
    printf "%-15s %-10.3f %-10.3f %-10.3f\n", "Subtraction", sub_sum/count, min_sub, max_sub;
    printf "%-15s %-10.3f %-10.3f %-10.3f\n", "Multiplication", mul_sum/count, min_mul, max_mul;
    printf "%-15s %-10.3f %-10.3f %-10.3f\n", "Division", div_sum/count, min_div, max_div;
    printf "%-15s %-10.3f\n", "Total", total_sum/count;
}' $OUTPUT_FILE

echo "Данные сохранены в $OUTPUT_FILE"