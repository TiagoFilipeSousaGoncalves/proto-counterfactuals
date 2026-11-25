#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu082112025
#SBATCH --mem=12288M
#SBATCH --job-name=cub_v16_r                 # Job name
#SBATCH -o cub_v16_r.out                     # STDOUT
#SBATCH -e cub_v16_r.err                     # STDERR

echo "CUB2002011 | Started | Training (Resume)"
echo "ProtoPNet | VGG16 | Fold 2"
python src/protopnet/models_train.py \
 --data_dir '/users5/cpca082112025/shared/datasets/cub2002011-dataset' \
 --dataset cub2002011 \
 --base_architecture vgg16 \
 --batchsize 32 \
 --num_workers 0 \
 --gpu_id 0 \
 --folds 2 \
 --timestamp '2026-11-09_17-43-45' \
 --resume \
 --checkpoint '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results/cub2002011/protopnet/vgg16/2026-11-09_17-43-45/fold_2/weights/vgg16_cub2002011_best.pt' \
 --output_dir '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results'

echo "CUB2002011 | Finished | Training (Resume)"
