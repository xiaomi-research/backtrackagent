for i in {1..8};
do
        echo $(expr $i - 1)
        CUDA_VISIBLE_DEVICES=$(expr $i - 1) python infer.py outputs/full/$1/"checkpoint-$(expr $i \* $2)" $i $1 >> inferlog 2>&1 &
done

cd /wqz/mnt/wuqinzhuo/coffee/LLaMA-Factory/
CUDA_VISIBLE_DEVICES=0 python infer_ckpt.py /wqz/mnt/wuqinzhuo/coffee/LLaMA-Factory/outputs/qwen2_xiaoai_stage2_1212/checkpoint-1250 10 qwen2_xiaoai_stage2_1212 >> inferlog_10 2>&1 &


