from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import pandas as pd
# from tqdm import tqdm

# path = sys.argv[1]
# num = sys.argv[2]
# name = sys.argv[3]
path = "/wqz/mnt/wuqinzhuo/coffee/LLaMA-Factory/outputs/qwen2_xiaoai_stage2_1212/checkpoint-1250"
num = "10"
name = "qwen2_xiaoai_stage2_1212"


print(path, num)

# default: Load the model on the available device(s)
model = Qwen2VLForConditionalGeneration.from_pretrained(
          path, torch_dtype="auto", device_map="auto"
)


# default processer
processor = AutoProcessor.from_pretrained("/wqz/mnt/shared/Qwen2-VL-7B-Instruct/")

df = pd.read_excel("multi_test_grounding.xlsx")


# par = tqdm(total=len(df))

ans = []
for i, row in df.iterrows():
    dian = row["label_plan"].split("点击")
    if len(dian) == 1:
        ans.append("")
        # par.update(1)
        continue
    else:
        dian = dian[1]

    try:
        messages = [
        {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": f"Starbucks_multi_test/{row['picture']}",
            },
            {"type": "text", "text": f"如何定位到界面中的“{dian}”。"},

        ],
        }
        ]

        # Preparation for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        )
        inputs = inputs.to(f"cuda")
    except BaseException:
        ans.append(output_text[0])
        # par.update(1)
        continue
    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    print(output_text[0])
    ans.append(output_text[0])
    # par.update(1)

df["answer"] = ans
df.to_csv(f"grounding/1213-100-{name}-test-ckpt{num}.csv")
