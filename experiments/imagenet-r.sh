# bash experiments/imagenet-r.sh [GPUID]
DATASET=ImageNet_R

OUTDIR_S=outputs/${DATASET}/5-task
OUTDIR=outputs/${DATASET}/10-task
OUTDIR_L=outputs/${DATASET}/20-task

GPUID=${1:-0}
REPEAT=5
OVERWRITE=0

mkdir -p $OUTDIR_S
mkdir -p $OUTDIR
mkdir -p $OUTDIR_L

# 5-task
python -u run.py --config configs/imagenet-r_5task.yaml --gpuid $GPUID --repeat $REPEAT --overwrite $OVERWRITE \
    --learner_type prompt --learner_name ProbabilisticPrompt \
    --prompt_param 10 8 1 --seeds 0 1 2 3 4 \
    --log_dir ${OUTDIR_S}/prob-prompt \
    --n_sample_train 30 --top_k_select 10 --alpha 0.9999 \
    --tau 0.9 --snap_momentum 0.99 \
    --use_mean_during_inference \
    --use_dist_kl --dist_kl_coef 0.000001

# 10-task
python -u run.py --config configs/imagenet-r_10task.yaml --gpuid $GPUID --repeat $REPEAT --overwrite $OVERWRITE \
    --learner_type prompt --learner_name ProbabilisticPrompt \
    --prompt_param 10 8 1 --seeds 0 1 2 3 4 \
    --log_dir ${OUTDIR}/prob-prompt \
    --n_sample_train 30 --top_k_select 10 --alpha 1.0 \
    --tau 0.9 --snap_momentum 0.9 \
    --use_mean_during_inference \
    --use_dist_kl --dist_kl_coef 0.000001

# 20-task
python -u run.py --config configs/imagenet-r_20task.yaml --gpuid $GPUID --repeat $REPEAT --overwrite $OVERWRITE \
    --learner_type prompt --learner_name ProbabilisticPrompt \
    --prompt_param 10 8 1 --seeds 0 1 2 3 4 \
    --log_dir ${OUTDIR_L}/prob-prompt \
    --n_sample_train 30 --top_k_select 10 --alpha 0.999 \
    --tau 0.99 --snap_momentum 0.9 \
    --use_mean_during_inference \
    --use_dist_kl --dist_kl_coef 0.000001

