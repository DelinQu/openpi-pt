# set environments
source scripts/env.sh
conda activate vla_next

dataset=configs/data-libero.yaml
dataset_name=$(basename ${dataset})

python fast/train_fast.py \
  --model-name-or-path ../pretrained/fast \
  --repo-id ${dataset} \
  --chunk-size 10 \
  --max-action-dim 32 \
  --run-name ${dataset_name%.*}