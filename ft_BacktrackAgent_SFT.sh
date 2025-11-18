#!/bin/bash
export WANDB_MODE="offline"
export WANDB_API_KEY='KEY'


MASTER_PORT="$(shuf -n 1 -i 60000-65000)"
deepspeed --master_port=${MASTER_PORT}  \
        src/llamafactory/launcher.py \
        --deepspeed examples/deepspeed/ds_z3_config.json \
        --model_name_or_path /wqz/mnt/shared/Qwen2-VL-7B-Instruct \
        --stage sft \
        --do_train \
        --finetuning_type full \
        --dataset mobile3m_0828_actionspace_train  \
        --overwrite_cache \
        --preprocessing_num_workers 16 \
        --output_dir ckpt/qwen2_1224_ActionSpace_size2408_minlei_e2 \
        --logging_steps 1 \
        --plot_loss \
        --overwrite_output_dir \
        --save_strategy epoch \
        --overwrite_output_dir \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 8 \
        --learning_rate 1e-5 \
        --num_train_epochs 2 \
        --lr_scheduler_type cosine \
        --warmup_ratio 0.1 \
        --bf16 \
        --save_only_model true \
        --ddp_timeout 18000000 \
        --template qwen2_vl \
        --cutoff_len 8192 \
        --freeze_vision_tower false \
        --flash_attn fa2 \
