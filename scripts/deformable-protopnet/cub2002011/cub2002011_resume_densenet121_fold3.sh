#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=gpu082112025
#SBATCH --mem=12288M
#SBATCH --job-name=cub_d121_r                # Job name
#SBATCH -o cub_d121_r.out                    # STDOUT
#SBATCH -e cub_d121_r.err                    # STDERR

echo "CUB2002011 | Started | Training (Resume)"
echo "Deformable-ProtoPNet | DenseNet121 | Fold 3"
python src/deformable-protopnet/models_train.py \
 --data_dir '/users5/cpca082112025/shared/datasets/cub2002011-dataset' \
 --dataset cub2002011 \
 --base_architecture densenet121 \
 --batchsize 32 \
 --subtractive_margin \
 --using_deform \
 --num_workers 0 \
 --gpu_id 0 \
 --folds 3 \
 --timestamp '2026-11-10_23-01-16' \
 --resume \
 --checkpoint '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results/cub2002011/deformable-protopnet/densenet121/2026-11-10_23-01-16/fold_3/weights/densenet121_cub2002011_best.pt' \
 --output_dir '/users5/cpca082112025/shared/experiments/tgoncalves/proto-counterfactuals/results'
 # --last_layer_fixed \

echo "CUB2002011 | Finished | Training (Resume)"
