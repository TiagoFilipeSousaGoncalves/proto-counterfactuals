#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu082112025
#SBATCH --mem=12288M
#SBATCH --job-name=cub_r34_r
#SBATCH -o cub_r34_r.out
#SBATCH -e cub_r34_r.err

echo "CUB2002011 | Started | Training (Resume)"
echo "Baseline | ResNet34 | Fold 3"
python src/baseline/models_train.py \
 --data_dir '/users5/cpca082112025/shared/datasets/cub2002011-dataset' \
 --dataset cub2002011 \
 --base_architecture resnet34 \
 --batchsize 64 \
 --num_workers 0 \
 --gpu_id 0 \
 --folds 3 \
 --timestamp '2026-11-08_23-20-01' \
 --resume \
 --checkpoint '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results/cub2002011/baseline/resnet34/2026-11-08_23-20-01/fold_3/weights/resnet34_cub2002011_best.pt' \
 --output_dir '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results'
 # --timestamp ''

echo "CUB2002011 | FINISHED (Resume)"
