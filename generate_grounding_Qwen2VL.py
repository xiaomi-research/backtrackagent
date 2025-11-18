from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import pandas as pd
# from tqdm import tqdm

# path = sys.argv[1]
# num = sys.argv[2]
# name = sys.argv[3]
path = "/wqz/mnt/shared/Qwen2-VL-7B-Instruct"
num = "1"
name = "Qwen2-VL-7B-Instruct"

print(path, num)

# default: Load the model on the available device(s)
model = Qwen2VLForConditionalGeneration.from_pretrained(
          path, torch_dtype="auto", device_map="auto"
)


# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
# model = Qwen2VLForConditionalGeneration.from_pretrained(
#     "Qwen/Qwen2-VL-7B-Instruct",
#     torch_dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
#     device_map="auto",
# )

# default processer
processor = AutoProcessor.from_pretrained("/wqz/mnt/shared/Qwen2-VL-7B-Instruct/")

# The default range for the number of visual tokens per image in the model is 4-16384.
# You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
# min_pixels = 256*28*28
# max_pixels = 1280*28*28
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)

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
            {"type": "text", "text": f"Please provide the bounding box coordinate of the region this sentence describes:{dian}"},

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
df.to_csv(f"grounding/1212-100-{name}-test-ckpt{num}.csv")
