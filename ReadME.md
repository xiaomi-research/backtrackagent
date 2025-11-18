BacktrackAgent
===========================

## Paper Link
[BacktrackAgent: Enhancing GUI Agent with Error Detection and
Backtracking Mechanism]

****
## 目录
* [Requirement](##Requirement)
* [Data](##Data)
* [Model](#Model)


## Requirement

```
av==13.1.0
bitsandbytes==0.43.3
datasets==2.21.0
fire==0.7.0
flash_attn==2.6.1
jieba==0.42.1
jsonlines==4.0.0
matplotlib==3.8.2
modelscope==1.18.1
nltk==3.9.1
peft==0.12.0
Pillow==9.4.0
psutil==5.9.0
pyav==13.1.0
PyYAML==6.0
regex==2023.12.25
rouge_chinese==1.0.3
setuptools==69.5.1
torch==2.4.0
transformers==4.45.2
trl==0.9.6 
defusedxml==0.7.1
```

```
if ModuleNotFoundError: No module named 'llamafactory'

git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e .
```


## Data

download these data and unzip them at Data dir.

|data description|data name|url|
|-----|-----|-----|
|Training_Generator_SFT|data/Mobile3M_0828_ActionSpace_train/data_multitask_LLaMA.json.json|https://huggingface.co/datasets/wuqinzhuo/BacktrackAgent|
|Training_Generator_RL|data/Mobile3M_0828_ActionSpace_train/data_multitask_LLaMA_qinghai.json|https://huggingface.co/datasets/wuqinzhuo/BacktrackAgent|
|Training_Judger|data/judgeResult_0116/reflect-genStep_qwen2_0122_judge_nextpage_multi_e1_-3k-extraStat.json|https://huggingface.co/datasets/wuqinzhuo/BacktrackAgent|
|Training_Reflector|data/Mobile3M_drawbox_1224_judge/Mobile3M_0121_judge_nextpage_newfolder.jsonl|https://huggingface.co/datasets/wuqinzhuo/BacktrackAgent|
|Mobile3M_dataset|Mobile3M|https://huggingface.co/datasets/xwk123/Mobile3M/tree/main|

The data example is:
```
    {
        "messages": [
            {
                "role": "user",
                "content": "<image>你可以使用的动作为：scroll(<box>[0,0][720,1068]</box>,up)\nscroll(<box>[0,0][720,1068]</box>,down)\nscroll(<box>[0,0][720,1068]</box>,left)\nscroll(<box>[0,0][720,1068]</box>,right)\nclick(<ref>上海</ref><box>[36,108][168,196]</box>)\nclick(<ref>浦发东望 川沙</ref><box>[190,133][401,171]</box>)\nclick(<ref>地图找房</ref><box>[610,170][690,196]</box>)\nscroll(<box>[0,356][720,1068]</box>,up)\nscroll(<box>[0,356][720,1068]</box>,down)\nscroll(<box>[0,356][720,1068]</box>,left)\nscroll(<box>[0,356][720,1068]</box>,right)\nclick(<ref>新房</ref><box>[57,495][109,531]</box>)\nclick(<ref>二手房</ref><box>[182,495][260,531]</box>)\nclick(<ref>租房</ref><box>[333,495][385,531]</box>)\nclick(<ref>商铺写字楼</ref><box>[432,495][562,531]</box>)\nclick(<ref>我是房东</ref><box>[583,495][687,531]</box>)\nscroll(<box>[0,544][720,684]</box>,up)\nscroll(<box>[0,544][720,684]</box>,down)\nscroll(<box>[0,544][720,684]</box>,left)\nscroll(<box>[0,544][720,684]</box>,right)\nclick(<ref>装修建材</ref><box>[35,628][131,661]</box>)\nclick(<ref>免费看房</ref><box>[173,628][269,661]</box>)\nclick(<ref>找小区</ref><box>[323,628][395,661]</box>)\nclick(<ref>品牌公寓</ref><box>[449,628][545,661]</box>)\nclick(<ref>养老生活</ref><box>[587,628][683,661]</box>)\nscroll(<box>[20,704][700,818]</box>,up)\nscroll(<box>[20,704][700,818]</box>,down)\nscroll(<box>[20,704][700,818]</box>,left)\nscroll(<box>[20,704][700,818]</box>,right)\nscroll(<box>[0,824][720,908]</box>,up)\nscroll(<box>[0,824][720,908]</box>,down)\nscroll(<box>[0,824][720,908]</box>,left)\nscroll(<box>[0,824][720,908]</box>,right)\nclick(<ref>推荐</ref><box>[0,852][104,895]</box>)\nclick(<ref>新房</ref><box>[104,852][208,895]</box>)\nclick(<ref>二手房</ref><box>[208,852][344,895]</box>)\nclick(<ref>租房</ref><box>[344,852][448,895]</box>)\nclick(<ref>商业地产</ref><box>[448,852][616,895]</box>)\nclick(<ref>装修</ref><box>[616,852][720,895]</box>)\nscroll(<box>[0,908][720,1068]</box>,up)\nscroll(<box>[0,908][720,1068]</box>,down)\nscroll(<box>[0,908][720,1068]</box>,left)\nscroll(<box>[0,908][720,1068]</box>,right)\nclick(<ref>com.anjuke.android.app:id/theme_view_pager</ref><box>[0,933][720,1068]</box>)\nclick(<ref>特价房专区</ref><box>[48,955][228,998]</box>)\nclick(<ref>好而不贵 特价好房源</ref><box>[48,1002][270,1035]</box>)\nclick(<ref>活动优惠</ref><box>[363,955][511,998]</box>)\nclick(<ref>参与即享更多权益</ref><box>[363,1002][555,1035]</box>)\nclick(<ref>3D售楼处</ref><box>[678,955][720,998]</box>)\nclick(<ref>看房黑科技</ref><box>[678,1002][720,1035]</box>)\nclick(<ref>公示专区</ref><box>[628,958][692,980]</box>)\nclick(<ref>消息</ref><box>[234,1136][306,1164]</box>)\nclick(<ref>视频探房</ref><box>[394,1136][506,1164]</box>)\nclick(<ref>我的</ref><box>[594,1136][666,1164]</box>)\n你需要完成如下任务：帮我在地图上查找并分析不同区域的房产热度，并搜索特定的房产信息。\n已完成的动作如下："
            },
            {
                "role": "assistant",
                "content": "click(<ref>地图找房</ref><box>[610,170][690,196]</box>)"
            }
        ],
        "images": [
            "/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_1_61_959_1266/anjuke0-screen.png"
        ]
    },

```

You need to change the "images:[/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_1_61_959_1266/anjuke0-screen.png]" in data  to your own path that saved Mobile3M dataset

If you want to change the dataset, you can modify the file_name in "data/dataset_info.json". 
Dataset example is:

```
  "mobile3m_0116_actionspace_train_qinghai": {
  "file_name": "data/Mobile3M_0828_ActionSpace_train/data_multitask_LLaMA_qinghai.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages",
      "images": "images"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant"
    }
  },
```


## Download Checkpoints

download these checkpoint and put them at you ckpt dir.


|model description|model name|url|
|-----|-----|-----|
|BacktrackAgent|BacktrackAgent_0131_just_judge|https://huggingface.co/wuqinzhuo/BacktrackAgent_0131_just_judge|
|BacktrackAgent-Judge|qwen2_0122_judge_nextpage_multi|https://huggingface.co/wuqinzhuo/qwen2_0122_judge_nextpage_multi|
|BacktrackAgent-Reflector|qwen2_0130_reflectnextpage_judgee1_e10_multi|https://huggingface.co/wuqinzhuo/qwen2_0130_reflectnextpage_judgee1_e10_multi|
|BacktrackAgent-SFT|qwen2_1224_ActionSpace_size2408_minlei_e2|https://huggingface.co/wuqinzhuo/qwen2_1224_ActionSpace_size2408_minlei_e2|

# Model
## Install
    pip install -r requirements.txt


## Train BacktrackAgent, Stage 2 RL
### Script
```
bash ft_BacktrackAgent.sh
```
### Code
```
export PYTHONPATH=./
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7



torchrun \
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


```

## Train BacktrackAgent, Stage 1 SFT
### Script

```
bash ft_BacktrackAgent_SFT.sh
```
### Code
```
export PYTHONPATH=./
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

```


## Train BacktrackAgent, Judger
### Script
bash ft_BacktrackAgent_Judger.sh
### Code
```
torchrun \
        --nproc_per_node=$RESOURCE_GPU \
        --nnodes=$WORLD_SIZE \
        --node_rank=$RANK \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        src/train.py \
        --deepspeed examples/deepspeed/ds_z3_config.json \
        --model_name_or_path /wqz/mnt/shared/Qwen2-VL-7B-Instruct \
        --stage sft \
        --do_train \
        --finetuning_type full \
        --dataset Mobile3M_0121_judge_nextpage_qinghai \
        --overwrite_cache \
        --preprocessing_num_workers 128 \
        --output_dir ckpt/qwen2_0122_judge_nextpage_multi \
        --logging_steps 5 \
        --plot_loss \
        --overwrite_output_dir \
        --save_strategy epoch \
        --overwrite_output_dir \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 4 \
        --learning_rate 1e-5 \
        --num_train_epochs 5 \
        --lr_scheduler_type cosine \
        --warmup_ratio 0.1 \
        --bf16 \
        --save_only_model true \
        --ddp_timeout 18000000 \
        --template qwen2_vl \
        --cutoff_len 8192 \
        --freeze_vision_tower false \
        --flash_attn fa2 \

```

## Train BacktrackAgent, Reflector
### Script
bash ft_BacktrackAgent_Reflector.sh
### Code
```
torchrun \
        --nproc_per_node=$RESOURCE_GPU \
        --nnodes=$WORLD_SIZE \
        --node_rank=$RANK \
        --master_addr=$MASTER_ADDR \
        --master_port=$MASTER_PORT \
        src/train.py \
        --deepspeed examples/deepspeed/ds_z3_config.json \
        --model_name_or_path /wqz/mnt/shared/Qwen2-VL-7B-Instruct \
        --stage sft \
        --do_train \
        --finetuning_type full \
        --dataset nextpage_e1_0122_27k   \
        --overwrite_cache \
        --preprocessing_num_workers 128 \
        --output_dir ckpt/qwen2_0130_reflectnextpage_judgee1_e10_multi \
        --logging_steps 5 \
        --plot_loss \
        --overwrite_output_dir \
        --save_strategy epoch \
        --overwrite_output_dir \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 4 \
        --learning_rate 1e-5 \
        --num_train_epochs 10 \
        --lr_scheduler_type cosine \
        --warmup_ratio 0.1 \
        --bf16 \
        --save_only_model true \
        --ddp_timeout 18000000 \
        --template qwen2_vl \
        --cutoff_len 8192 \
        --freeze_vision_tower false \
        --flash_attn fa2 \

```


## Inference, Generate Solution Tree
### Script
```
cd test
python python test_0127_seen_ActionSpace_nextpageJudge_drawboxReflect.py --model ckpt/BacktrackAgent_0131_just_judge/checkpoint-2028 --judge_model  ckpt/qwen2_0122_judge_nextpage_multi/checkpoint-2355   --reflect_model  ckpt/qwen2_0130_reflectnextpage_judgee1_e10_multi/checkpoint-2140    --output_dir  test/result/test_0127_seen-gen-just_judge-judge-nextpage-e1-reflector-reflectnextpage.json  
```

## Eval
### Script
Use generated results to eval
```
cd test

python test_0106_chain_reflection_acc_detail.py --json_dir  result/test_0127_seen-gen-just_judge-judge-nextpage-e1-reflector-reflectnextpage.json  
```


### License

The dataset of this project is licensed under the [**Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.

The source code of the this is licensed under the [**Apache 2.0**](http://www.apache.org/licenses/LICENSE-2.0)  license.

#### Summary of Terms
- **Attribution**: You must give appropriate credit, provide a link to the license, and indicate if changes were made.
- **NonCommercial**: You may not use the material for commercial purposes.
- **ShareAlike**: If you remix, transform, or build upon the material, you must distribute your contributions under the same license as the original.


#### License Badge
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

### 5. Citation
If you'd like to use our benchmark or cite this paper, please kindly use the reference below:


