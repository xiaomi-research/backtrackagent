
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import pandas as pd
# from tqdm import tqdm
import sys

path = sys.argv[1]
num = sys.argv[2]
name = sys.argv[3]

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


# Tap(position=[0.5, 0.35])
# Swipe(position=\"up\")
# Typing(position=[0.41, 0.12],text=\"抹茶可可碎片星冰乐\")\nTap(position=[0.89, 0.12])
# End()
# scroll(<box>[0.000,0.037][1.000,0.925]</box>,up)
# click(<ref>爆款精选</ref><box>[0.032,0.123][0.193,0.151]</box>)
# input(<ref>请输入手机号</ref><box>[0.265,0.401][0.933,0.437]</box>, 北京市)
def Mobile3MAction_to_xiaoaiAction(actionStr):
    actionList = actionStr.split("\n")
    newactionList = []
    for action in actionList:
        try:
            if action.startswith("click"):
                pos_str = action.split("<box>[")[1].split("</box>")[0]
                pos1 = float(pos_str.split(",")[0].strip())
                pos2 = float(pos_str.split(",")[1].split("]")[0].strip())

                new_acion = f"Tap(position=[{pos1}, {pos2}])"
                newactionList.append(new_acion)
            elif action.startswith("scroll"):
                direction = action.split("</box>")[-1].split(",")[-1].split(")")[0]
                new_acion = f"Swipe(position=\"{direction}\")"
                newactionList.append(new_acion)
            elif action.startswith("input"):
                pos_str = action.split("<box>[")[1].split("</box>")[0]
                pos1 = float(pos_str.split(",")[0].strip())
                pos2 = float(pos_str.split(",")[1].split("]")[0].strip())

                key = action.split("</box>,")[1].split(")")[0].strip()

                new_acion = f"Typing(position=[{pos1}, {pos2}],text=\"{key}\")"
                newactionList.append(new_acion)
            else:
                newactionList.append(action)
        except BaseException:
            newactionList.append(action)
    return "\n".join(newactionList)


# default processer
processor = AutoProcessor.from_pretrained("/wqz/mnt/shared/Qwen2-VL-7B-Instruct/")

# The default range for the number of visual tokens per image in the model is 4-16384.
# You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
# min_pixels = 256*28*28
# max_pixels = 1280*28*28
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)

df = pd.read_excel("multi_test.xlsx")

# par = tqdm(total=len(df))

ans = []
for i, row in df.iterrows():

    messages = [
        {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": f"Starbucks_multi_test/{row['picture']}",
            },
           {"type": "text", "text": f"<image>你是个可以分析手机屏幕的AI视觉助手，接下来你会收到一个来自用户的点击手机屏幕上的某个UI元素的请求，你需要根据收到的请求检测并定位符合描述的UI元素的位置，这个UI元素可能是文本也可能是屏幕上的某个图案。检测并定位后你需要按照格式先输出Plan，再输出一段代码语言Action。用户的请求是：\n{row['query']}"},
          # {"type": "text", "text": row['query']},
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

    # Inference: Generation of the output
    generated_ids = model.generate(**inputs, max_new_tokens=256)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    # print(output_text[0])
    action1 = Mobile3MAction_to_xiaoaiAction(output_text[0])
    print("output:", output_text[0])
    print("gen action:", action1)
    print("ground action:", row['label_norm_action'])

    ans.append(action1)
    print("#####################################")
    print(output_text[0])
    print("")
    # par.update(1)

df["answer"] = ans
df.to_csv(f"test/image-{name}-test-ckpt{num}.csv")
