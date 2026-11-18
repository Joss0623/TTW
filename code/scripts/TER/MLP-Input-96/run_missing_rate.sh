#!/bin/bash

# ==========================================
# 实验一：缺失数据鲁棒性 (Missing Rate)
# 数据集：ECL, ETTm1 | 长度：96-960
# 对比模型：TERNet vs PatchTST
# 并行策略：4张显卡同时跑不同的组合
# ==========================================

MISSING_RATES=(0.1)
HORIZONS=(720 960)

echo "🚀 开始多卡并行训练..."

# ===================================================================
# [任务 1] GPU 7: 跑 ECL 数据集 - TERNet 模型
# ===================================================================
(
  for rate in "${MISSING_RATES[@]}"; do
      for pred_len in "${HORIZONS[@]}"; do
          echo "[GPU 7] Running TERNet on ECL | Missing: $rate | Horizon: $pred_len"
          python -u run.py \
            --is_training 1 \
            --root_path /home/home_new/qsmx/pycodes/BasicTS/datasets/raw_data/Electricity/ \
            --data_path Electricity.csv \
            --model_id ECL \
            --model_id_name ECL_${pred_len}_Missing_${rate}_TERNet \
            --model TERNet \
            --data custom \
            --features M \
            --seq_len 96 \
            --pred_len $pred_len \
            --enc_in 321 \
            --pattern 24 \
            --cycle_pattern 'daily+weekly' \
            --pattern_nums 2 \
            --missing_rate $rate \
            --batch_size 64 \
            --train_epochs 30 \
            --gpu 1 \
            --device '1,2,3,4,5,6,7' \
            --use_multi_gpu > logs_gpu7_ternet_ecl.txt 2>&1
      done
  done
  echo "[GPU 7] TERNet on ECL 全部跑完！"
) &


# # ===================================================================
# # [任务 2] GPU 1: 跑 ECL 数据集 - PatchTST 模型
# # ===================================================================
# (
#   for rate in "${MISSING_RATES[@]}"; do
#       for pred_len in "${HORIZONS[@]}"; do
#           echo "[GPU 1] Running PatchTST on ECL | Missing: $rate | Horizon: $pred_len"
#           python -u run.py \
#             --is_training 1 \
#             --root_path /home/home_new/qsmx/pycodes/BasicTS/datasets/raw_data/Electricity/ \
#             --data_path Electricity.csv \
#             --model_id ECL \
#             --model_id_name ECL_${pred_len}_Missing_${rate}_PatchTST \
#             --model PatchTST \
#             --data custom \
#             --features M \
#             --seq_len 96 \
#             --pred_len $pred_len \
#             --enc_in 321 \
#             --missing_rate $rate \
#             --batch_size 64 \
#             --train_epochs 10 \
#             --e_layers 1 --n_heads 16 --d_model 128 --d_ff 128 \
#             --gpu 1 > logs_gpu1_patchtst_ecl.txt 2>&1
#       done
#   done
#   echo "[GPU 1] PatchTST on ECL 全部跑完！"
# ) &


# # ===================================================================
# # [任务 3] GPU 2: 跑 ETTm1 数据集 - TERNet 模型
# # ===================================================================
# (
#   for rate in "${MISSING_RATES[@]}"; do
#       for pred_len in "${HORIZONS[@]}"; do
#           echo "[GPU 2] Running TERNet on ETTm1 | Missing: $rate | Horizon: $pred_len"
#           python -u run.py \
#             --is_training 1 \
#             --root_path /home/home_new/qsmx/pycodes/BasicTS/datasets/raw_data/ETT-small/ \
#             --data_path ETTm1.csv \
#             --model_id ETTm1 \
#             --model_id_name ETTm1_${pred_len}_Missing_${rate}_TERNet \
#             --model TERNet \
#             --data ETTm1 \
#             --features M \
#             --seq_len 96 \
#             --pred_len $pred_len \
#             --enc_in 7 \
#             --pattern 96 \
#             --cycle_pattern 'daily+yearly' \
#             --pattern_nums 2 \
#             --missing_rate $rate \
#             --batch_size 245 \
#             --train_epochs 30 \
#             --gpu 2 > logs_gpu2_ternet_ettm1.txt 2>&1
#       done
#   done
#   echo "[GPU 2] TERNet on ETTm1 全部跑完！"
# ) &


# # ===================================================================
# # [任务 4] GPU 3: 跑 ETTm1 数据集 - PatchTST 模型
# # ===================================================================
# (
#   for rate in "${MISSING_RATES[@]}"; do
#       for pred_len in "${HORIZONS[@]}"; do
#           echo "[GPU 3] Running PatchTST on ETTm1 | Missing: $rate | Horizon: $pred_len"
#           python -u run.py \
#             --is_training 1 \
#             --root_path /home/home_new/qsmx/pycodes/BasicTS/datasets/raw_data/ETT-small/ \
#             --data_path ETTm1.csv \
#             --model_id ETTm1 \
#             --model_id_name ETTm1_${pred_len}_Missing_${rate}_PatchTST \
#             --model PatchTST \
#             --data ETTm1 \
#             --features M \
#             --seq_len 96 \
#             --pred_len $pred_len \
#             --enc_in 7 \
#             --missing_rate $rate \
#             --batch_size 32 \
#             --train_epochs 10 \
#             --e_layers 3 --n_heads 16 --d_model 128 --d_ff 256 \
#             --gpu 3 > logs_gpu3_patchtst_ettm1.txt 2>&1
#       done
#   done
#   echo "[GPU 3] PatchTST on ETTm1 全部跑完！"
# ) &

# # 等待所有后台任务完成
# wait
# echo "🎉 所有实验运行完毕！"