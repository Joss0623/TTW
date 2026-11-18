#!/bin/bash

model_name=TERNet
model_type='mlp'
seq_len=336
pred_len=336
cycle_pattern="daily"
pattern_num=1

# 核心：定义 pattern 数组和对应的随机种子数组
pattern_vals=(12   18   24   48   96  144)
random_seeds=(2021 2022 2023 2026 2025 2024)

results_file="result.txt"

# 定义要连续跑的 4 个数据集
datasets=("Weather")

for dataset in "${datasets[@]}"
do
    echo "=================================================================="
    echo " 🌟 Starting Sensitivity Analysis for Dataset: $dataset "
    echo "=================================================================="

    # 根据当前数据集自动配置参数
    case $dataset in
        "ETTh1")
            root_path_name="/home/home_new/qsmx/pycodes/BasicTS/datasets/raw_data/ETTh1/"
            data_path_name="ETTh1.csv"
            model_id_name="ETTh1"
            data_name="ETTh1"
            enc_in=7
            steps_per_day=24  # 1小时采样
            ;;
        "ETTm1")
            # 注：如果你的 ETTm1 和 ETTh1 都在 ETT-small 文件夹下，请自行调整这里的 root_path_name
            root_path_name="/home/home_new/qsmx/pycodes/BasicTS/datasets/raw_data/ETTm1/"
            data_path_name="ETTm1.csv"
            model_id_name="ETTm1"
            data_name="ETTm1"
            enc_in=7
            steps_per_day=96  # 15分钟采样 (24 * 4)
            ;;
        "Weather")
            root_path_name="/home/home_new/qsmx/pycodes/BasicTS/datasets/raw_data/Weather/"
            data_path_name="Weather.csv"
            model_id_name="Weather"
            data_name="custom"
            enc_in=21
            steps_per_day=144 # 10分钟采样 (24 * 6)
            ;;
    esac

    # 内层循环：遍历 Pattern 和 Seed
    for i in "${!pattern_vals[@]}"
    do
        pattern_val="${pattern_vals[i]}"
        random_seed="${random_seeds[i]}"
        
        search_pattern="${model_id_name}_${seq_len}_${pred_len}_P${pattern_val}_${model_name}_${data_name}_ftM_sl${seq_len}_pl${pred_len}_cycle${pattern_val}_cycle_pattern_${cycle_pattern}_nums_${pattern_num}_${model_type}_seed${random_seed}"
        
        if grep -q "$search_pattern" "$results_file"; then
            echo " [Skipped] Results already exist for $search_pattern"
        else
            echo " 🚀 Running $dataset: Pattern (P) = $pattern_val | Seed = $random_seed | steps_per_day = $steps_per_day"
            
            python -u run.py \
              --is_training 1 \
              --root_path "$root_path_name" \
              --data_path "$data_path_name" \
              --model_id_name "$model_id_name" \
              --model_id "${model_id_name}_${seq_len}_${pred_len}_P${pattern_val}" \
              --model "$model_name" \
              --data "$data_name" \
              --features M \
              --steps_per_day $steps_per_day \
              --seq_len $seq_len \
              --pred_len $pred_len \
              --enc_in $enc_in \
              --pattern $pattern_val \
              --cycle_pattern "$cycle_pattern" \
              --pattern_nums $pattern_num \
              --model_type "$model_type" \
              --train_epochs 30 \
              --patience 10 \
              --itr 1 --batch_size 256 --random_seed $random_seed \
              --gpu 5 \
              --device '5,6' \
              --use_multi_gpu
        fi
    done
done

echo "✅✅✅ All datasets and sensitivity runs have successfully completed!"