from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from transformers.generation import GenerationConfig
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import re
import os
import numpy as np
from tqdm import tqdm
import json
import argparse
from test_515_prompt import *
from gpt import *
from sklearn.metrics import f1_score
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from PIL import Image, ImageDraw, ImageFont
import time
# from data.template.template_cn_multi import *
import spacy
# from data.template.template_cn_multi import *
nlp = spacy.load("en_core_web_sm")
w = 720
h = 1280
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def load_image(image_file, input_size=448, max_num=6):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(image) for image in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


def get_image_dimensions(image_path):
    with Image.open(image_path) as img:
        width, height = img.size
        return width, height


def convert_relative_to_absolute(relative_x, relative_y, image_width, image_height):
    # print(relative_x)
    absolute_x = int(relative_x * image_width)
    absolute_y = int(relative_y * image_height)
    return absolute_x, absolute_y


image_width, image_height = 412, 732


def convert_absolute_to_relative(x, y, width, height):
    return x / width, y / height


def preprocess(text):
    doc = nlp(text.lower())
    return [token.text for token in doc if not token.is_punct and not token.is_stop]


def calculate_f1_score(pred_text, true_text):
    # 将输入文本转换为小写
    pred_text = pred_text.lower()
    true_text = true_text.lower()

    # 如果小写的预测文本是答案的一部分，直接返回 1
    if pred_text in true_text:
        return 1.0

    # 否则，计算 F1 分数
    pred_tokens = set(preprocess(pred_text))
    true_tokens = set(preprocess(true_text))

    if len(pred_tokens) == 0 or len(true_tokens) == 0:
        return 0.0

    # 计算 Precision 和 Recall
    common_tokens = pred_tokens & true_tokens
    precision = len(common_tokens) / len(pred_tokens)
    recall = len(common_tokens) / len(true_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


def calculate_distance(point1, point2):
    return np.linalg.norm(np.array(point1) - np.array(point2))


def evaluate_action(pred_action, true_action, image_width, image_height):
    pattern = r'\[(\d+),(\d+)\]\[(\d+),(\d+)\]'
    pred_match = re.search(pattern, pred_action)
    true_match = re.search(pattern, true_action)
    if not isinstance(pred_action, (str, bytes)) or not isinstance(true_action, (str, bytes)):
        return 1
    if true_action == "STATUS_TASK_COMPLETE":  # single使用 # 原数据用prompt指示single只执行一步动作。
        return 1

    if "click" in pred_action and "click" in true_action:
        if pred_match and true_match:
            pred_touch = [float(pred_match.group(1)), float(pred_match.group(2))]
            true_touch = [float(true_match.group(1)), float(true_match.group(2))]

            pred_touch_rel = convert_absolute_to_relative(pred_touch[0], pred_touch[1], image_width, image_height)
            true_touch_rel = convert_absolute_to_relative(true_touch[0], true_touch[1], image_width, image_height)
            print("distance", calculate_distance(pred_touch_rel, true_touch_rel))
            return 1 if calculate_distance(pred_touch_rel, true_touch_rel) <= 0.14 else 0

    elif "scroll" in pred_action and "scroll" in true_action:
        pred_direction_match = re.search(r'scroll.*</box>,\s(\w+)\)', pred_action)
        true_direction_match = re.search(r'scroll.*</box>,\s(\w+)\)', true_action)

        if pred_direction_match and true_direction_match:
            pred_direction = pred_direction_match.group(1)
            true_direction = true_direction_match.group(1)
            return 1 if pred_direction == true_direction else 0
        else:
            # Handle the case where direction matches are None
            return 0

    elif "type" in pred_action and "type" in true_action:
        pred_text_match = re.search(r'type\((.*)\)', pred_action)
        true_text_match = re.search(r'type\((.*)\)', true_action)

        if pred_text_match and true_text_match:
            pred_text = pred_text_match.group(1)
            true_text = true_text_match.group(1)
            return calculate_f1_score(pred_text, true_text)
        else:
            # Handle the case where text matches are None
            return 0
    elif "input" in pred_action and "input" in true_action:
        pred_text_match = re.search(r'input.*</box>,\s(\w+)\)', pred_action)
        true_text_match = re.search(r'input.*</box>,\s(\w+)\)', true_action)

        if pred_text_match and true_text_match:
            pred_text = pred_text_match.group(1).strip()
            true_text = true_text_match.group(1).strip()
            return calculate_f1_score(pred_text, true_text)
        else:
            # Handle the case where text matches are None
            return 0
    elif "special_action" in pred_action and "special_action" in true_action:
        return 1 if pred_action == true_action else 0

    elif "STATUS_TASK_COMPLETE" in pred_action and "STATUS_TASK_COMPLETE" in true_action:
        return 1 if pred_action == true_action else 0

    return 0


def convert_actions(action):
    result = None
    touch_point = [1, 1]
    lift_point = [1, 1]
    action_type = action["action_type"]
    touch = action.get("touch_point")
    lift = action.get("lift_point")
    typed_text = action.get("typed_text", "")
    pattern = r'\[(\d+\.\d+), (\d+\.\d+)\]'
    # pattern_1 = r'[(\d+\.\d+)(\d+\.\d+)\]'

    # 使用正则表达式进行匹配
    match = re.search(pattern, touch)

    if match:
        touch_point[0] = float(match.group(1))
        touch_point[1] = float(match.group(2))

    # 使用正则表达式进行匹配
    match = re.search(pattern, lift)

    if match:
        lift_point[0] = float(match.group(1))
        lift_point[1] = float(match.group(2))

    # print(touch_point[0], touch_point[1])

    if action_type == "DUAL_POINT":
        touch_point[0], touch_point[1] = convert_relative_to_absolute(touch_point[0], touch_point[1], image_width, image_height)
        lift_point[0], lift_point[1] = convert_relative_to_absolute(lift_point[0], lift_point[1], image_width, image_height)
        if touch_point == lift_point:
            return f"click(<ref></ref><box>[{touch_point[0]},{touch_point[1]}][{lift_point[0]},{lift_point[1]}]</box>)"
        else:
            direction = ""
            if touch_point[1] > lift_point[1]:
                direction = "up"
            elif touch_point[1] < lift_point[1]:
                direction = "down"
            elif touch_point[0] > lift_point[0]:
                direction = "left"
            elif touch_point[0] < lift_point[0]:
                direction = "right"
            return f"scroll(<box>[{touch_point[0]},{touch_point[1]}][{lift_point[0]},{lift_point[1]}]</box>, {direction})"

    elif action_type == "TYPE":
        return f"type({typed_text})"

    elif action_type == "PRESS_BACK" or action_type == "PRESS_ENTER" or action_type == "PRESS_HOME":
        return f"special_action({action_type})"
    elif action_type == "STATUS_TASK_COMPLETE":
        return f"STATUS_TASK_COMPLETE"

    return result


def process_achis(action_history):
    result = []

    for action in action_history[:-1]:
        action = "{" + action + "}"
        action = json.loads(action)
        action_pro = convert_actions(action)
        result.append(action_pro)
    return result


def generate_input(input):
    instruction = input["goal_cn"]
    action_history = input["action_history"]
    result = process_achis(action_history)
    return f"你需要完成如下任务：{instruction}。已完成的动作如下：" + "\n".join(result)


def generate_output(output):
    output = "{" + output["target_action"] + "}"
    action = json.loads(output)
    return convert_actions(action)


def draw_image_threetype_autoui(action, image_path):
    align_width, align_height = 412, 732
    new_image_path = image_path.replace("/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/", "/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main-drawbox/")
    final_path = image_path[:]
    # new_image_path=image_path[:]
    if "scroll" in action:
        try:
            direction = action.split(",")[-1].split(")")[0].strip()
            flag_str = "-" + direction + ".png"
            final_path = new_image_path.split(".png")[0] + flag_str

            if not os.path.exists(final_path):
                image = Image.open(image_path)
                width, height = image.size
                if direction == "up":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2, height // 2 - height // 4)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] - 20, end_point[1] + 40), (end_point[0] + 20, end_point[1] + 40)], fill="red")

                if direction == "down":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2, height // 2 + height // 4)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] - 20, end_point[1] - 40), (end_point[0] + 20, end_point[1] - 40)], fill="red")
                if direction == "left":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2 - width // 4, height // 2)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] + 40, end_point[1] + 20), (end_point[0] + 40, end_point[1] - 20)], fill="red")
                if direction == "right":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2 + width // 4, height // 2)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] - 40, end_point[1] + 20), (end_point[0] - 40, end_point[1] - 20)], fill="red")

                new_image_dir = "/".join(new_image_path.split("/")[:-1])
                os.makedirs(new_image_dir, mode=511, exist_ok=True)
                # dest = shutil.copy(image_path, new_image_path)
                # 存储
                # plt.savefig(final_path, bbox_inches='tight', pad_inches=0, transparent=True)
                image.save(final_path)
                # plt.savefig(final_path, dpi=orig_width / (fig.get_size_inches()[0]), bbox_inches='tight', pad_inches=0)
        except Exception as e:
            print(e)
            print(action)
            final_path = image_path[:]
    elif "input" in action:
        if "<box>" in action:
            try:
                # input(<ref>输入终点</ref><box>[106,130][483,200]</box>,  '天安门广场')
                box_str = action.split("<box>")[1].split("</box>")[0]
                x1 = box_str.split(",")[0].split("[")[1]
                y1 = box_str.split(",")[1].split("]")[0]
                x2 = box_str.split(",")[1].split("[")[1]
                y2 = box_str.split(",")[2].split("]")[0]
                # output_dir="/wqz/mnt/wuqinzhuo/Backtrack/dataset/Mobile3M_draw_box_merge_1217_1224_judge_all/"

                input_text = action.split(",  \'")[-1].split("\')")[0].strip()
                # flag_str="-"+x1+"_"+y1+"_"+x2+"_"+y2+"_"+input_text+".png"
                flag_str = "-" + str(x1) + "_" + str(y1) + "_" + str(x2) + "_" + str(y2) + "_" + input_text + ".png"
                final_path = new_image_path.split(".png")[0] + flag_str

                if not os.path.exists(final_path):

                    image = Image.open(image_path)
                    orig_width, orig_height = image.size
                    draw = ImageDraw.Draw(image)

                    width1 = (int(x2) + int(x1)) // 2
                    height1 = (int(y2) + int(y1)) // 2
                    draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline="red", width=20)
                    font = ImageFont.truetype('SimSun.ttf', 24)
                    ascent, descent = font.getsize(input_text)
                    width1 = width1 - ascent // 2
                    height1 = height1 - descent // 2
                    draw.text((width1, height1), input_text, font=font, fill='red')
                    new_image_dir = "/".join(new_image_path.split("/")[:-1])
                    os.makedirs(new_image_dir, mode=511, exist_ok=True)
                    image.save(final_path)
            except Exception as e:
                print(e)
                print(action)
                final_path = image_path[:]

    elif "<box>" in action:
        try:
            box_str = action.split("<box>")[1].split("</box>")[0]
            x1 = box_str.split(",")[0].split("[")[1]
            y1 = box_str.split(",")[1].split("]")[0]
            x2 = box_str.split(",")[1].split("[")[1]
            y2 = box_str.split(",")[2].split("]")[0]

            # output_dir="/wqz/mnt/wuqinzhuo/Backtrack/dataset/Mobile3M_draw_box_merge_1217_1224_judge_all/"
            flag_str = "-" + str(x1) + "_" + str(y1) + "_" + str(x2) + "_" + str(y2) + ".png"
            final_path = new_image_path.split(".png")[0] + flag_str

            if not os.path.exists(final_path):
                image = Image.open(image_path)
                orig_width, orig_height = image.size
                draw = ImageDraw.Draw(image)

                draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline="red", width=20)
                # rect1 = patches.Rectangle((int(x1), int(y1)), width1, height1, linewidth=2, edgecolor='r', facecolor='none')

                new_image_dir = "/".join(new_image_path.split("/")[:-1])
                os.makedirs(new_image_dir, mode=511, exist_ok=True)
                # dest = shutil.copy(image_path, new_image_path)
                # 存储
                # plt.savefig(final_path, bbox_inches='tight', pad_inches=0, transparent=True)
                image.save(final_path)
                # plt.savefig(final_path, dpi=orig_width / (fig.get_size_inches()[0]), bbox_inches='tight', pad_inches=0)
        except Exception as e:
            print(e)
            print(action)
            final_path = image_path[:]
    # print("final_path",final_path)
    return final_path


def align_action(action, image_path, orig_width, orig_height):
    align_width, align_height = 412, 732
    if "<box>" in action:
        box_str = action.split("<box>")[1].split("</box>")[0]
        x1 = box_str.split(",")[0].split("[")[1]
        y1 = box_str.split(",")[1].split("]")[0]
        x2 = box_str.split(",")[1].split("[")[1]
        y2 = box_str.split(",")[2].split("]")[0]
        # output_dir="/wqz/mnt/wuqinzhuo/Backtrack/dataset/Mobile3M_draw_box_merge_1217_1224_judge_all/"

        a1 = float(x1) / align_width
        a2 = float(x2) / align_width
        b1 = float(y1) / align_height
        b2 = float(y2) / align_height

        y1 = int(a1 * orig_height)
        y2 = int(a2 * orig_height)
        x1 = int(b1 * orig_width)
        x2 = int(b1 * orig_width)

        new_str2 = "[" + str(x1) + "," + str(y1) + "][" + str(x2) + "," + str(y2) + "]"
        new_action2 = action.replace(box_str, new_str2)
        return new_action2
    else:
        return action


def draw_image_threetype_autoui_old(action, image_path, orig_width, orig_height):
    try:
        action = align_action(action, image_path, orig_width, orig_height)
    except Exception as e:
        print(e)
        print(action)
    # print("image_path",image_path)
    # print("align action",action)
    align_width, align_height = 412, 732
    new_image_path = image_path.replace("/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/", "/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main-drawbox/")
    final_path = image_path[:]
    # new_image_path=image_path[:]
    if "scroll" in action:
        try:
            direction = action.split(",")[-1].split(")")[0].strip()
            flag_str = "-" + direction + ".png"
            final_path = new_image_path.split(".png")[0] + flag_str

            if not os.path.exists(final_path):
                image = Image.open(image_path)
                width, height = image.size
                if direction == "up":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2, height // 2 - height // 4)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] - 20, end_point[1] + 40), (end_point[0] + 20, end_point[1] + 40)], fill="red")

                if direction == "down":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2, height // 2 + height // 4)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] - 20, end_point[1] - 40), (end_point[0] + 20, end_point[1] - 40)], fill="red")
                if direction == "left":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2 - width // 4, height // 2)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] + 40, end_point[1] + 20), (end_point[0] + 40, end_point[1] - 20)], fill="red")
                if direction == "right":
                    start_point = (width // 2, height // 2)
                    end_point = (width // 2 + width // 4, height // 2)
                    draw = ImageDraw.Draw(image)
                    draw.line([start_point, end_point], fill="red", width=10)
                    draw.polygon([end_point, (end_point[0] - 40, end_point[1] + 20), (end_point[0] - 40, end_point[1] - 20)], fill="red")

                new_image_dir = "/".join(final_path.split("/")[:-1])
                os.makedirs(new_image_dir, mode=511, exist_ok=True)
                # dest = shutil.copy(image_path, new_image_path)
                # 存储
                # plt.savefig(final_path, bbox_inches='tight', pad_inches=0, transparent=True)
                image.save(final_path)
                # plt.savefig(final_path, dpi=orig_width / (fig.get_size_inches()[0]), bbox_inches='tight', pad_inches=0)
        except Exception as e:
            print(e)
            print(action)
            final_path = image_path[:]
    elif "input" in action:
        if "<box>" in action:
            try:
                # input(<ref>输入终点</ref><box>[106,130][483,200]</box>,  '天安门广场')
                box_str = action.split("<box>")[1].split("</box>")[0]
                x1 = box_str.split(",")[0].split("[")[1]
                y1 = box_str.split(",")[1].split("]")[0]
                x2 = box_str.split(",")[1].split("[")[1]
                y2 = box_str.split(",")[2].split("]")[0]
                # output_dir="/wqz/mnt/wuqinzhuo/Backtrack/dataset/Mobile3M_draw_box_merge_1217_1224_judge_all/"

                input_text = action.split(",  \'")[-1].split("\')")[0].strip()
                # flag_str="-"+x1+"_"+y1+"_"+x2+"_"+y2+"_"+input_text+".png"
                flag_str = "-" + str(x1) + "_" + str(y1) + "_" + str(x2) + "_" + str(y2) + "_" + input_text + ".png"
                final_path = new_image_path.split(".png")[0] + flag_str

                if not os.path.exists(final_path):

                    image = Image.open(image_path)
                    orig_width, orig_height = image.size
                    draw = ImageDraw.Draw(image)

                    width1 = (int(x2) + int(x1)) // 2
                    height1 = (int(y2) + int(y1)) // 2
                    draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline="red", width=20)
                    font = ImageFont.truetype('SimSun.ttf', 24)
                    ascent, descent = font.getsize(input_text)
                    width1 = width1 - ascent // 2
                    height1 = height1 - descent // 2
                    draw.text((width1, height1), input_text, font=font, fill='red')
                    new_image_dir = "/".join(final_path.split("/")[:-1])
                    os.makedirs(new_image_dir, mode=511, exist_ok=True)
                    image.save(final_path)
            except Exception as e:
                print(e)
                print(action)
                final_path = image_path[:]

    elif "<box>" in action:
        try:
            box_str = action.split("<box>")[1].split("</box>")[0]
            x1 = box_str.split(",")[0].split("[")[1]
            y1 = box_str.split(",")[1].split("]")[0]
            x2 = box_str.split(",")[1].split("[")[1]
            y2 = box_str.split(",")[2].split("]")[0]

            # output_dir="/wqz/mnt/wuqinzhuo/Backtrack/dataset/Mobile3M_draw_box_merge_1217_1224_judge_all/"
            flag_str = "-" + str(x1) + "_" + str(y1) + "_" + str(x2) + "_" + str(y2) + ".png"
            final_path = new_image_path.split(".png")[0] + flag_str

            if not os.path.exists(final_path):
                image = Image.open(image_path)
                orig_width, orig_height = image.size
                draw = ImageDraw.Draw(image)

                draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline="red", width=20)
                # rect1 = patches.Rectangle((int(x1), int(y1)), width1, height1, linewidth=2, edgecolor='r', facecolor='none')

                new_image_dir = "/".join(final_path.split("/")[:-1])
                os.makedirs(new_image_dir, mode=511, exist_ok=True)
                # dest = shutil.copy(image_path, new_image_path)
                # 存储
                # plt.savefig(final_path, bbox_inches='tight', pad_inches=0, transparent=True)
                image.save(final_path)
                # plt.savefig(final_path, dpi=orig_width / (fig.get_size_inches()[0]), bbox_inches='tight', pad_inches=0)
        except Exception as e:
            print(e)
            print(action)
            final_path = image_path[:]
    # print("final_path",final_path)
    return final_path


def get_parser():
    parser = argparse.ArgumentParser(description="Agent for mobile phone")
    parser.add_argument('--temperature', type=float, default=0.1, help='temperature')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_size2408_minlei_e2/checkpoint-61782', help='model to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_general_e2/checkpoint-4236', help='model to use')
    parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_google_e2/checkpoint-25606', help='model to use')
    parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_google_e2/checkpoint-25606', help='model to use')
    parser.add_argument('--reflect_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_google_e2/checkpoint-25606', help='model to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_install_e2/checkpoint-12522', help='model to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_single_e2/checkpoint-1194', help='model to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_webshop_e2/checkpoint-18222', help='model to use')

    # general
    # parser.add_argument('--dataset', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/blip/general_blip_test', help='dataset to use')
    # parser.add_argument('--imagepath', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/blip/general_blip_test', help='test json to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/auto-ui/AutoUI_e2-general.json', help='dataset to use')

    # google
    parser.add_argument('--dataset', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/blip/google_apps_blip_test', help='dataset to use')
    parser.add_argument('--imagepath', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/t5/google_apps_blip_test', help='test json to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/auto-ui/AutoUI_e2-google.json', help='dataset to use')
    parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/auto-ui/qwen2_1224_autoui_google_e2-google.json', help='dataset to use')
    # install
    # parser.add_argument('--dataset', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/blip/install_blip_test', help='dataset to use')
    # parser.add_argument('--imagepath', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/t5/install_blip_test', help='test json to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/auto-ui/AutoUI_e2-install.json', help='dataset to use')
    # web shopping
    # parser.add_argument('--dataset', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/blip/web_shopping_blip_test', help='dataset to use')
    # parser.add_argument('--imagepath', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/t5/web_shopping_blip_test', help='test json to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/auto-ui/AutoUI_e2-web_shopping.json', help='dataset to use')

    # single
    # parser.add_argument('--dataset', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/blip/single_blip_test', help='test json to use')
    # parser.add_argument('--imagepath', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/dataset/Auto-UI-main/blip/single_blip_test', help='test json to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/auto-ui/AutoUI_box_mixture-single.json', help='dataset to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/auto-ui/qwen2_1224_autoui_single_e2-single.json', help='dataset to use')

    return parser


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    torch.manual_seed(1234)
    model_path = args.model
    model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype="auto", device_map="auto"
    )
    # processor = AutoProcessor.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained("/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1217_ActionSpace_e3/checkpoint-6087/")
    judge_model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.judge_model, torch_dtype="auto", device_map="auto"
    )
    reflect_model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.reflect_model, torch_dtype="auto", device_map="auto"
    )
    print("model path", model_path)
    print(args.judge_model)
    print(args.reflect_model)
    print(args.output_dir)

    prompt_reflection = "反思：这并不是您第一次尝试生成下一步动作，之前尝试的下一步动作都失败了。以下是一些之前尝试的下一步动作：\n{next_action}\n请注意，您现在处于轨迹的中间阶段。首先，您需要分析当前状态、已完成的动作和任务，与之前尝试的下一步动作进行对比。接着，您需要生成一个与之前所有下一步动作都不同的新动作。"
    prompt_judgment = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n{next_action}\n最终判断：下一步动作是否有助于完成任务? (yes or no)"

    base_path = args.dataset
    base_image_path = args.imagepath
    output_path = args.output_dir
    output_dir = "/".join(output_path.split("/")[:-1])
    print("output_dir", output_dir)
    os.makedirs(output_dir, mode=511, exist_ok=True)
    all_data = []
    total_iou = 0
    total_f1 = 0
    count = 0
    episode_dirs = [episode_dir for episode_dir in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, episode_dir))]
    turn = 0
    print("len(episode_dirs)", len(episode_dirs))

    total_step_time = 0.0
    total_generate_time = 0.0
    total_draw_time = 0.0
    total_judge_time = 0.0
    total_reflect_time = 0.0
    # # 使用 tqdm 显示进度条
    for episode_dir in tqdm(episode_dirs, desc="Processing episodes"):
        episode_path = os.path.join(base_path, episode_dir)
        episode_image_path = os.path.join(base_image_path, episode_dir)
        # print(episode_image_path)
        turn += 1
        # if turn < 678:
        #     continue

        if os.path.isdir(episode_path):
            # 遍历每个 episode 目录下的 step 目录
            for step_dir in os.listdir(episode_path):
                step_path = os.path.join(episode_path, step_dir)
                step_image_path = os.path.join(episode_image_path, step_dir)
                if os.path.isdir(step_path):
                    meta_data_path = os.path.join(step_path, "meta_data.json")
                    image_path = os.path.join(step_image_path, "image.png")
                    # print(meta_data_path)
                    # print(image_path)
                    if os.path.exists(meta_data_path):
                        try:
                            with open(meta_data_path, "r", encoding='UTF-8') as fp:
                                metadata = json.load(fp)
                                question = generate_input(metadata)
                                output = generate_output(metadata)
                                if output is None:
                                    continue
                        except json.JSONDecodeError as e:
                            print(f"Error decoding JSON from file {meta_data_path}: {e}")
                            continue

                    if os.path.exists(image_path):
                        t1 = time.time()
                        messages = [
                            {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "image": image_path,
                                },
                                {"type": "text", "text": "<image>" + question},
                                # {"type": "text", "text": row['query']},
                                ],
                            }
                        ]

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
                        predicted_answer = output_text[0].strip()
                        response_old = predicted_answer[:]

                        ########################################
                        t2 = time.time()

                        html_text_input = "<image>" + question + "\n" + prompt_judgment.format(next_action=predicted_answer)
                        new_input = html_text_input.replace("\n最终判断：下一步动作是否有助于完成任务", "\n下一步动作造成的变化如下：<image>\n最终判断：下一步动作是否有助于完成任务")

                        action = predicted_answer[:]
                        final_path = image_path[:]

                        image = Image.open(image_path)
                        orig_width, orig_height = image.size

                        final_path = draw_image_threetype_autoui_old(action, final_path, orig_width, orig_height)
                        print("image_path", image_path)
                        print("final_path", final_path)
                        t3 = time.time()

                        messages_judge = [
                            {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image_path, },
                                {"type": "image", "image": final_path, },
                                {"type": "text", "text": new_input},
                                ],
                            }
                        ]
                        text = processor.apply_chat_template(
                            messages_judge, tokenize=False, add_generation_prompt=True
                        )
                        image_inputs, video_inputs = process_vision_info(messages_judge)
                        inputs_judge = processor(
                            text=[text],
                            images=image_inputs,
                            videos=video_inputs,
                            padding=True,
                            return_tensors="pt",
                        )
                        inputs_judge = inputs_judge.to(f"cuda")
                        generated_ids = judge_model.generate(**inputs_judge, max_new_tokens=256)
                        generated_ids_trimmed = [
                            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs_judge.input_ids, generated_ids)
                        ]
                        output_text_judge = processor.batch_decode(
                            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                        )
                        response_judge = output_text_judge[0]

                        t4 = time.time()
                        ########################################
                        reflect_flag = False

                        if response_judge == "no":
                            reflect_Query = "<image>" + question + "\n" + prompt_reflection.format(next_action=predicted_answer)
                            new_input = reflect_Query.replace("\n请注意，您现在处于轨迹的中间阶段。", "\n下一步动作造成的变化如下：<image>\n请注意，您现在处于轨迹的中间阶段。")

                            messages = [
                                {"role": "user", "content": [
                                    {"type": "image", "image": image_path},
                                    {"type": "image", "image": final_path},
                                    {"type": "text", "text": new_input},
                                    # {"type": "text", "text": row['query']},
                                    ],
                                }
                            ]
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
                            generated_ids = reflect_model.generate(**inputs, max_new_tokens=256)
                            generated_ids_trimmed = [
                                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                            ]
                            output_text = processor.batch_decode(
                                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                            )
                            print("response_judge", response_judge)
                            print("before", predicted_answer)

                            predicted_answer = output_text[0].strip()
                            print("after", predicted_answer)

                        else:
                            print("response_judge", response_judge)

                        t5 = time.time()

                        # f1_scores = [compute_f1(predicted_answer, gt) for gt in gt_answers]
                        # best_f1 = max(f1_scores)
                        # total_f1 += best_f1
                        width, height = get_image_dimensions(image_path)
                        f1_score = evaluate_action(predicted_answer, output, width, height)
                        print(predicted_answer)
                        print(output)
                        print(f1_score)

                        total_f1 += f1_score

                        # match = re.search(r'\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]', response)
                        # if match:
                        #     bounds = [match.group(1), match.group(2)]
                        #     x1_pred, y1_pred = map(int, bounds[0].split(','))
                        #     x2_pred, y2_pred = map(int, bounds[1].split(','))
                        #     iou = [calculate_iou(x1_pred, y1_pred, x2_pred, y2_pred, gt) for gt in gt_boxes]
                        #     best_iou = max(iou)
                        #     total_iou += best_iou
                        # else:
                        #     total_iou += 0
                        #     print("未匹配成功！")

                        count += 1
                        # average_iou = total_iou / count
                        average_f1 = total_f1 / count
                        print(f"[average F1]: {average_f1}")

                        total_step_time += t5 - t1
                        total_generate_time += t2 - t1
                        total_draw_time += t3 - t2
                        total_judge_time += t4 - t3
                        total_reflect_time += t5 - t4
                        print('step time:%.6f' % (total_step_time / count))
                        print('generate time:%.6f' % (total_generate_time / count))
                        print('draw time:%.6f' % (total_draw_time / count))
                        print('judgetime:%.6f' % (total_judge_time / count))
                        print('Reflecttime:%.6f' % (total_reflect_time / count))

                        data = {
                            "image_id": meta_data_path,
                            "question": question,
                            "predict_answer": predicted_answer,
                            "ground_truth": output,
                            "best_f1": f1_score,
                            "average_f1": average_f1,
                        }
                        all_data.append(data)
                        if count % 500 == 0:
                            with open(output_path, "w", encoding='UTF-8') as fp:
                                json.dump(all_data, fp, ensure_ascii=False, indent=4)

    with open(output_path, "w", encoding='UTF-8') as fp:
        json.dump(all_data, fp, ensure_ascii=False, indent=4)
    print(len(all_data))
