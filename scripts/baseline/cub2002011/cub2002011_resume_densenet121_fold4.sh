#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu082112025
#SBATCH --mem=12288M
#SBATCH --job-name=cub_d121_r
#SBATCH -o cub_d121_r.out
#SBATCH -e cub_d121_r.err

echo "CUB2002011 | Started | Training (Resume)"
echo "Baseline | DenseNet121 | Fold 4"
python src/baseline/models_train.py \
 --data_dir '/users5/cpca082112025/shared/datasets/cub2002011-dataset' \
 --dataset cub2002011 \
 --base_architecture densenet121 \
 --batchsize 64 \
 --num_workers 0 \
 --gpu_id 0 \
 --folds 4 \
 --timestamp '2026-11-08_22-53-23' \
 --resume \
 --checkpoint '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results/cub2002011/baseline/densenet121/2026-11-08_22-53-23/fold_4/weights/densenet121_cub2002011_best.pt' \
 --output_dir '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results'
 # --timestamp ''

echo "CUB2002011 | FINISHED (Resume)"
