#!/bin/bash

# Компиляция
echo "Компиляция программы..."
nvcc sum_parallel.cu -o sum_parallel || exit 1

# Параметры теста
RUNS=100
TIMEFILE="times.txt"
rm -f $TIMEFILE

echo "Запуск тестов (100 итераций)..."
for ((i=1; i<=$RUNS; i++)); do
    echo -n "Запуск $i/$RUNS..."
    # Запуск программы и извлечение времени из вывода
    TIME_LINE=$(./sum_parallel | grep "TIME:")
    TIME_VALUE=$(echo $TIME_LINE | awk '{print $2}')
    echo "$TIME_VALUE" >> $TIMEFILE
    echo " $TIME_VALUE сек"
done

# Статистика
TOTAL=$(awk '{sum += $1} END {print sum}' $TIMEFILE)
AVG=$(awk '{sum += $1} END {print sum/NR}' $TIMEFILE)
MIN=$(sort -n $TIMEFILE | head -1)
MAX=$(sort -n $TIMEFILE | tail -1)

echo "--------------------------------"
echo "Общее время: $TOTAL сек"
echo "Среднее время: $AVG сек"
echo "Минимальное время: $MIN сек"
echo "Максимальное время: $MAX сек"
echo "--------------------------------"

# Очистка
rm -f $TIMEFILE