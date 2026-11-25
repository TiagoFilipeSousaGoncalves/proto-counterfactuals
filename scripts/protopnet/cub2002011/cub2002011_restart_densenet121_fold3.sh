#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu082112025
#SBATCH --mem=12288M
#SBATCH --job-name=cub_d121_rs               # Job name
#SBATCH -o cub_d121_rs.out                   # STDOUT
#SBATCH -e cub_d121_rs.err                   # STDERR

echo "CUB2002011 | Started | Training (Restart)"
echo "ProtoPNet | DenseNet121 | Fold 3"
python src/protopnet/models_train.py \
 --data_dir '/users5/cpca082112025/shared/datasets/cub2002011-dataset' \
 --dataset cub2002011 \
 --base_architecture densenet121 \
 --batchsize 32 \
 --num_workers 0 \
 --gpu_id 0 \
 --folds 3 \
 --output_dir '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results'
 # --timestamp ''

echo "CUB2002011 | Finished | Training (Restart)"
