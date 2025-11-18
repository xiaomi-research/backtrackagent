#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE="offline"
export WANDB_API_KEY='KEY'


# 环境变量配置
export OMP_NUM_THREADS=20            # 设置线程数，优化多线程性能
export NCCL_NET_GDR_LEVEL=2          # 启用 GPU Direct RDMA
export NCCL_IB_GID_INDEX=3           # 设置 GID 索引，适配 InfiniBand 或 RoCE 配置
export NCCL_IB_DISABLE=0             # 启用 InfiniBand 支持
export NCCL_IB_RETRY_CNT=7           # 设置 RDMA 重试次数
export CUDA_LAUNCH_BLOCKING=0        # 启用 CUDA 异步执行
export NCCL_DEBUG=INFO               # 降低 NCCL 日志等级
export NCCL_NET_PLUGIN=none          # 指定不使用 NCCL 网络插件

# 分布式环境变量
RESOURCE_GPU=${RESOURCE_GPU:-2}      # 每节点使用的 GPU 数量
WORLD_SIZE=${WORLD_SIZE:-1}          # 总节点数
RANK=${RANK:-0}                      # 当前节点的排名
MASTER_ADDR=${MASTER_ADDR:-localhost} # 主节点地址
MASTER_PORT=${MASTER_PORT:-10086}    # 主节点通信端口

#tj-3008206-agent-backtrack-v7-master-0
#tj-3008206-agent-backtrack-v7-worker-0
#tj-3008206-agent-backtrack-v7-worker-1
#tj-3008206-agent-backtrack-v7-worker-2
#MASTER_PORT="$(shuf -n 1 -i 60000-65000)"# 启动分布式训练
torchrun \
        --nproc_per_node=$RESOURCE_GPU \
        --nnodes=$WORLD_SIZE \
        --node_rank=$RANK \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        src/train.py \
        --deepspeed examples/deepspeed/ds_z3_config.json \
        --model_name_or_path ckpt/qwen2_1224_ActionSpace_size2408_minlei_e2/checkpoint-8116 \
        --stage sft \
        --do_train \
        --finetuning_type full \
        --reward_model_type full \
        --dataset mobile3m_0116_actionspace_train_qinghai   \
        --overwrite_cache \
        --preprocessing_num_workers 128 \
        --output_dir ckpt/BacktrackAgent_0131_just_judge \
        --logging_steps 5 \
        --plot_loss \
        --save_strategy "steps" \
        --save_steps 1000 \
        --save_total_limit 10 \
        --overwrite_output_dir \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 4 \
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
        --max_new_tokens 512 \

