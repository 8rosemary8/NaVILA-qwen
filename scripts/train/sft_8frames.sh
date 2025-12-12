#!/bin/bash
export CUDA_VISIBLE_DEVICES=4,5,6,7
export NCCL_P2P_DISABLE="1"
export NCCL_IB_DISABLE="1"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:32
export CUDA_LAUNCH_BLOCKING=1
# Skip CUDA version check for DeepSpeed (temporary workaround for CUDA 12.9 vs 12.1 mismatch)
export DS_SKIP_CUDA_CHECK=1
# Set CUDA library paths for conda environment (needed for CPU Adam compilation)
export LD_LIBRARY_PATH=/home/liuhao/.conda/envs/navila/lib:$LD_LIBRARY_PATH
export LIBRARY_PATH=/home/liuhao/.conda/envs/navila/lib:$LIBRARY_PATH

OUTPUT="./checkpoints/navila-8b-8f-r2r"
GPUS_PER_NODE=4 n_node=1 MASTER_ADDR=localhost MASTER_PORT=29500 CURRENT_RANK=0 

torchrun --nnodes=$n_node --nproc_per_node=$GPUS_PER_NODE --master_port=$MASTER_PORT \
    --master_addr $MASTER_ADDR --node_rank=$CURRENT_RANK \
    llava/train/train_mem.py \
    --longvila_sampler True \
    --deepspeed ./scripts/zero3_offload.json \
    --model_name_or_path /data/cs25-liuh/project/navila/NaVILA/navila-siglip-llama3-8b-v1.5-pretrain \
    --version llama_3 \
    --seed 10 \
    --data_mixture r2r \
    --vision_tower google/siglip-so400m-patch14-384 \
    --mm_vision_select_feature cls_patch \
    --mm_projector mlp_downsample \
    --num_video_frames 8 \
    --tune_vision_tower True\
    --tune_mm_projector True \
    --tune_language_model True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio resize \
    --bf16 True \
    --output_dir $OUTPUT \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 10 \
    --do_eval False \
    --save_strategy "steps" \
    --save_steps 20 \
    --fps 0.0 \
    --save_total_limit 1 \
    --learning_rate 1e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to wandb
