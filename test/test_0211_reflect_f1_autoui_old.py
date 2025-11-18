from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from transformers.generation import GenerationConfig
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
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import InterpolationMode
from action_space_check import *
import spacy
import random
from template.template_cn_multi import *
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


def calculate_iou(response, target_box):
    if response == target_box:
        return 1

    match1 = re.search(r'\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]', response)
    if match1:
        bounds1 = [match1.group(1), match1.group(2)]
        # 解析bounds字符串"[x1,y1][x2,y2]"
        x1_pred, y1_pred = map(int, bounds1[0].split(','))
        x2_pred, y2_pred = map(int, bounds1[1].split(','))
        if args.model == "qwen-vl":
            x1_pred, y1_pred, x2_pred, y2_pred = (
                        int(x1_pred / 1000 * w),
                        int(y1_pred / 1000 * h),
                        int(x2_pred / 1000 * w),
                        int(y2_pred / 1000 * h)
                        )
    else:
        match1 = re.search(r'\(([0-9]+,[0-9]+)\),\(([0-9]+,[0-9]+)\)', response)
        if match1:
            bounds1 = [match1.group(1), match1.group(2)]
            # 解析bounds字符串"(x1,y1),(x2,y2)"
            x1_pred, y1_pred = map(int, bounds1[0].split(','))
            x2_pred, y2_pred = map(int, bounds1[1].split(','))
            if args.model == "qwen-vl":
                x1_pred, y1_pred, x2_pred, y2_pred = (
                        int(x1_pred / 1000 * w),
                        int(y1_pred / 1000 * h),
                        int(x2_pred / 1000 * w),
                        int(y2_pred / 1000 * h)
                        )
        else:
            return 0

    match2 = re.search(r'\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]', target_box)
    if match2:
        bounds2 = [match2.group(1), match2.group(2)]
        # 解析bounds字符串"[x1,y1][x2,y2]"
        x1_target, y1_target = map(int, bounds2[0].split(','))
        x2_target, y2_target = map(int, bounds2[1].split(','))
    else:
        return 0
        # 计算交集区域的坐标
    x1_inter = max(x1_pred, x1_target)
    y1_inter = max(y1_pred, y1_target)
    x2_inter = min(x2_pred, x2_target)
    y2_inter = min(y2_pred, y2_target)

    # 计算交集区域的宽度和高度
    inter_width = max(0, x2_inter - x1_inter)
    inter_height = max(0, y2_inter - y1_inter)

    # 计算交集区域的面积
    inter_area = inter_width * inter_height

    # 计算每个框的面积
    pred_area = (x2_pred - x1_pred) * (y2_pred - y1_pred)
    target_area = (x2_target - x1_target) * (y2_target - y1_target)

    # 计算并集区域的面积
    union_area = pred_area + target_area - inter_area

    # 计算交并比
    iou = inter_area / union_area if union_area != 0 else 0

    return iou


def calculate_ocr(predict, target):  # 做文本准确度计算
    if predict == target:
        return 1
    if "click" in target:
        match = re.search(r'<ref>([^\n]+)</ref>', target)
        if match:
            text_match = match.group(1)
            # print("target:", text_match)
            if text_match in predict:
                return 1
            else:
                return 0
        else:
            print("#############")
            print(target)
            print(predict)
            return 0
    if "input" in target:
        match = re.search(r'<ref>([^\n]+)</ref>', target)
        if match:
            text_match = match.group(1)
            if text_match in predict:
                return 1
            else:
                return 0
        else:
            print("#############")
            print(target)
            print(predict)
            return 0
    if "scroll" in target:
        match1 = re.search(r'</box>,([^,]+)\)', predict)
        match2 = re.search(r'</box>,([^,]+)\)', target)
        if match1 and match2:
            direction1 = match1.group(1)
            direction2 = match2.group(1)
            if direction1 == direction2:
                return 1
            else:
                return 0
        else:
            # print(predict)
            # print(target)
            return 0
    else:
        return 0


def calculate_scroll_parameters(bounds, direction):
    match = re.search(r'\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]', bounds)
    bounds = [match.group(1), match.group(2)]
    # 解析bounds字符串"[x1,y1][x2,y2]"
    x1, y1 = map(int, bounds[0].split(','))
    x2, y2 = map(int, bounds[1].split(','))

    # 计算中点坐标
    mid_x = (x1 + x2) // 2
    mid_y = (y1 + y2) // 2

    # 定义滚动偏移量
    offset_x = (x2 - x1) // 4
    offset_y = (y2 - y1) // 4

    # 根据方向计算滚动起始和结束坐标
    scroll_directions = {
        'up': ([mid_x, mid_y + offset_y], [mid_x, mid_y - offset_y]),
        'down': ([mid_x, mid_y - offset_y], [mid_x, mid_y + offset_y]),
        'left': ([mid_x + offset_x, mid_y], [mid_x - offset_x, mid_y]),
        'right': ([mid_x - offset_x, mid_y], [mid_x + offset_x, mid_y])
    }

    return scroll_directions[direction]


def process_short_action_long_action(answer, html2action):  # 将模型输入的指令转化为实际格式
    # click(<p id="com.anjuke.android.app:id/messageCountTextView" package="com.anjuke.android.app" class="android.widget.TextView" clickable="true"> 1 </p>)
    # click(<ref>5000元/m²</ref><box>[304,400][450,462]</box>)
    parts = answer.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input

    if action == 'click':
        params = []
        params.append(parts[1].rstrip(')'))
    else:
        params = parts[1].rstrip(')').split(', ') if len(parts) > 1 else []
    scroll_boxes = {}
    if action == 'click':
        for key, value in html2action.items():
            if key == answer:
                return f"click({value})"
    elif action == 'scroll':
        # scroll(<box>[0,148][720,1184]</box>,up)
        # [0,148][720,1184]
        # scroll(([180, 688], [540, 688]))
        match = re.search(r'scroll\(<box>\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]</box>,(\w+)\)', answer)
        if match:
            bound = f'[{match.group(1)}][{match.group(2)}]'
            direction = match.group(3)
            params_command = calculate_scroll_parameters(bound, direction)
            coords = params_command
            formatted_coords = f"scroll(([{coords[0][0]}, {coords[0][1]}], [{coords[1][0]}, {coords[1][1]}]))"
            return formatted_coords

    elif action == 'input':
        action_command = 'input'
        # print(html2action.keys())
        # print(html2action.values())
        # print(params)
        input_word = params[1].strip()
        for key, value in html2action.items():
            if key == answer:
                return f"{action_command}({value}, {input_word})"
            if key == params[0]:
                return f"{action_command}({value}, {input_word})"

    return answer


def generate_input(input):
    instruction = input["goal_cn"]
    action_history = input["action_history"]
    result = process_achis(action_history)
    return f"你需要完成如下任务：{instruction}。已完成的动作如下：" + "\n".join(result)


def generate_output(output):
    output = "{" + output["target_action"] + "}"
    action = json.loads(output)
    return convert_actions(action)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        return data


def load_dict(path):
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        data_dict = json.loads(data)
        return data_dict


def get_action_by_id(all_action_id, id_):
    for action in all_action_id:
        if all_action_id[action] == id_:
            return action
    return None


def backtrack(response, output, output_dir_path, eposide_path, curr_path, all_action_id, data_all2unique):
    if response.startswith("STATUS"):
        return False
    if response.startswith("scroll"):
        return False

    with open(output_dir_path + "/" + curr_path + "-xml.txt", 'r', encoding='utf-8') as f:
        xml_before = f.read().strip()
    with open(output_dir_path + "/" + curr_path + "-html.txt", 'r', encoding='utf-8') as f:
        html_before = f.read().strip()
    icons_before, inputs_before, bounds_before, html2action_before = box_actions_generate(html_before, xml_before)

    action_space = []
    for key in html2action_before:
        if key.startswith("<ref>"):
            action_space.append("input(" + key + ",)")
        else:
            action_space.append(key)

    long_action1 = process_short_action_long_action(response, html2action_before)
    # print("#############################")
    # print("response",response)
    # print("long_action1",long_action1)

    # long_action2=process_short_action_long_action(output, html2action_before)
    # action_id2 = all_action_id[long_action2]
    # next_page2=curr_path+"_"+str(action_id2)
    # print("next_page2",next_page2)
    # print("data_all2unique[next_page2]", data_all2unique[next_page2]) ##assert data_all2unique[next_page2]==next_page2, 这个会失败，因为当时选的时候就没有选unique的页面，这是一个失误
    # print("eposide_path",eposide_path)
    # assert next_page2 in data_all2unique
    # assert data_all2unique[next_page2]==next_page2
    # assert next_page2 in eposide_path

    if long_action1 not in all_action_id:
        return True
    action_id = all_action_id[long_action1]

    # print("eposide_path",eposide_path)
    next_page = curr_path + "_" + str(action_id)
    # print("next_page",next_page)

    if next_page in data_all2unique:
        return False
        if data_all2unique[next_page] == next_page:  # assert data_all2unique[next_page2]==next_page2, 这个会失败，因为当时选的时候就没有选unique的页面，这是一个失误
            return False
        else:
            # print("data_all2unique[next_page]",data_all2unique[next_page])
            return True
    return True


def gen_next_path(response, output, output_dir_path, eposide_path, curr_path, reach_path, all_action_id, data_all2unique):
    if response.startswith("STATUS"):
        return reach_path
    if response.startswith("scroll"):
        if response == output:
            action_id = output_dir_path.split(curr_path)[1].split("_")[1]
            next_page = reach_path + "_" + str(action_id)
        else:
            print("&&&&&&&&&&&&&&&&&&&&&&&&&&&&&")
            print(response)
            print(output)

    with open(output_dir_path + "/" + curr_path + "-xml.txt", 'r', encoding='utf-8') as f:
        xml_before = f.read().strip()
    with open(output_dir_path + "/" + curr_path + "-html.txt", 'r', encoding='utf-8') as f:
        html_before = f.read().strip()
    icons_before, inputs_before, bounds_before, html2action_before = box_actions_generate(html_before, xml_before)

    action_space = []
    for key in html2action_before:
        if key.startswith("<ref>"):
            action_space.append("input(" + key + ",)")
        else:
            action_space.append(key)

    long_action1 = process_short_action_long_action(response, html2action_before)

    if long_action1 not in all_action_id:
        if response.startswith("scroll"):
            print(long_action1)
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        return reach_path
    action_id = all_action_id[long_action1]

    # print("eposide_path",eposide_path)
    next_page = reach_path + "_" + str(action_id)

    if next_page in data_all2unique:
        return data_all2unique[next_page]
    return next_page


def draw_image_justbox(action, image_path):
    # action=response[:]
    final_path = image_path[:]
    new_image_path = image_path[:]
    if "<box>" in action:
        try:
            box_str = action.split("<box>")[1].split("</box>")[0]
            x1 = box_str.split(",")[0].split("[")[1]
            y1 = box_str.split(",")[1].split("]")[0]
            x2 = box_str.split(",")[1].split("[")[1]
            y2 = box_str.split(",")[2].split("]")[0]
            # output_dir="/wqz/mnt/wuqinzhuo/Backtrack/dataset/Mobile3M_draw_box_merge_1217_1224_judge_all/"
            flag_str = "-" + x1 + "_" + y1 + "_" + x2 + "_" + y2 + ".png"
            final_path = new_image_path.split(".png")[0] + flag_str

            if not os.path.exists(final_path):

                image = Image.open(image_path)
                orig_width, orig_height = image.size
                draw = ImageDraw.Draw(image)

                width1 = int(x2) - int(x1)
                height1 = int(y2) - int(y1)
                draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline="red", width=5)
                # rect1 = patches.Rectangle((int(x1), int(y1)), width1, height1, linewidth=2, edgecolor='r', facecolor='none')

                new_image_dir = "/".join(new_image_path.split("/")[:-1])
                os.makedirs(new_image_dir, mode=511, exist_ok=True)
                # dest = shutil.copy(image_path, new_image_path)
                # 存储
                # plt.savefig(final_path, bbox_inches='tight', pad_inches=0, transparent=True)
                image.save(final_path)
                # plt.savefig(final_path, dpi=orig_width / (fig.get_size_inches()[0]), bbox_inches='tight', pad_inches=0)
        except BaseException:
            print(action)
    print("final_path", final_path)
    return final_path


def draw_image_threetype(action, image_path, output_dir):
    new_image_path = image_path.replace("/zk/corpus/arm_01/", output_dir)
    final_path = image_path[:]
    # new_image_path=image_path[:]
    if "scroll" in action:
        try:
            direction = action.split(",")[-1].split(")")[0]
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
                flag_str = "-" + x1 + "_" + y1 + "_" + x2 + "_" + y2 + "_" + input_text + ".png"
                final_path = new_image_path.split(".png")[0] + flag_str

                if not os.path.exists(final_path):
                    image = Image.open(image_path)
                    orig_width, orig_height = image.size
                    draw = ImageDraw.Draw(image)

                    width1 = (int(x2) + int(x1)) // 2
                    height1 = (int(y2) + int(y1)) // 2
                    draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline="red", width=5)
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
            flag_str = "-" + x1 + "_" + y1 + "_" + x2 + "_" + y2 + ".png"
            final_path = new_image_path.split(".png")[0] + flag_str

            if not os.path.exists(final_path):

                image = Image.open(image_path)
                orig_width, orig_height = image.size
                draw = ImageDraw.Draw(image)

                width1 = int(x2) - int(x1)
                height1 = int(y2) - int(y1)
                draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline="red", width=5)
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
                print("not exists: ", final_path)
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
                    print("not exists: ", final_path)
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
                print("not exists: ", final_path)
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


def get_parser():
    parser = argparse.ArgumentParser(description="Agent for mobile phone")
    parser.add_argument('--temperature', type=float, default=0.1, help='temperature')
    # parser.add_argument('--json_path', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/LLaMA-Factory/data/Mobile3M_0828_ActionSpace_test_seen/data_multitask.json', help='annotation json to use')
    parser.add_argument('--json_path', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/qwen2_1224_ActionSpace_size2408_minlei_e2-reach_backtrack.json', help='annotation json to use')
    parser.add_argument('--dataset', type=str, default='/zk/corpus/arm_01', help='dataset to use')

    # parser.add_argument('--model', type=str, default='/zk/corpus/ckpt/MobileVLM_0828_ActionSpace_e3_0830_epoch/checkpoint-1000-e2', help='model to use')
    # parser.add_argument('--output_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/Seen_1212_reach_MobileVLM_0828_ActionSpace_e2.json', help='dataset to use')

    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1217_ActionSpace_e3/checkpoint-6087', help='model to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1219_ActionSpace_e3_noresize/checkpoint-6087', help='model to use')

    # parser.add_argument('--output_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/Seen_1219_reach_backtrack_qwen2_1219_ActionSpace_e3_noresize.json', help='dataset to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_ActionSpace_size2408_minlei_e2/checkpoint-8116', help='model to use')
    # parser.add_argument('--output_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/qwen2_1224_ActionSpace_size2408_minlei_e2-reach_backtrack.json', help='dataset to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1223_Resize_traceback_judgepair_reflect_e3/checkpoint-20780', help='model to use')
    # parser.add_argument('--output_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/qwen2_1223_Resize_traceback_judgepair_reflect_e3-reach_reflection.json', help='dataset to use')
    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1223_Resize_traceback_judgeall_reflect_e3/checkpoint-33980', help='model to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_reflection-e2-qwen2_1223_Resize_traceback_judgeall_reflect_e3.json', help='dataset to use')

    # parser.add_argument('--model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_ActionSpace_size2408_minlei_e2/checkpoint-8116', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1226_sep_judge_pair_e2/checkpoint-3030', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1226_sep_judge_all_e2/checkpoint-16232', help='model to use')
    # parser.add_argument('--reflect_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1226_sep_reflect_e2/checkpoint-1516', help='model to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgepair_reflect-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1226_sep_judge_pair_e2-qwen2_1226_sep_reflect_e2.json', help='dataset to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgeall_reflect-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1226_sep_judge_all_e2-qwen2_1226_sep_reflect_e2.json', help='dataset to use')

    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1228_sep_judge_pair_e10/checkpoint-15150', help='model to use')

    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1228_sep_judge_all_e5/checkpoint-8116', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1228_sep_judge_all_e5/checkpoint-16233', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1228_sep_judge_all_e5/checkpoint-24349', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1228_sep_judge_all_e5/checkpoint-32466', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1228_sep_judge_all_e5/checkpoint-40580', help='model to use')
    # parser.add_argument('--reflect_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1228_sep_reflect_e10/checkpoint-7580', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1231_2generate_judge_all_e5/checkpoint-10711', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1231_2generate_judge_all_e5/checkpoint-21423', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1231_2generate_judge_all_e5/checkpoint-32135', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1231_2generate_judge_all_e5/checkpoint-42847', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1231_2generate_judge_all_e5/checkpoint-53555', help='model to use')

    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_draw_box_merge_1217_1224_judge_all_threetype_e5/checkpoint-10711', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_draw_box_merge_1217_1224_judge_all_threetype_e5/checkpoint-21423', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_draw_box_merge_1217_1224_judge_all_threetype_e5/checkpoint-32135', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_draw_box_merge_1217_1224_judge_all_threetype_e5/checkpoint-42847', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_draw_box_merge_1217_1224_judge_all_threetype_e5/checkpoint-53555', help='model to use')

    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgepaire10_reflecte10-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1228_sep_judge_pair_e10-qwen2_1228_sep_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/judge_f1_threetype_e5-qwen2_draw_box_merge_1217_1224_judge_all_threetype_e5.json', help='dataset to use')

    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0109_drawbox_1224_judge_threetype_withStat_e5/checkpoint-51390', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0109_drawbox_1224_judge_threetype_withStat_e5/checkpoint-41113', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0109_drawbox_1224_judge_threetype_withStat_e5/checkpoint-30834', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0109_drawbox_1224_judge_threetype_withStat_e5/checkpoint-20556', help='model to use')
    # parser.add_argument('--judge_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0109_drawbox_1224_judge_threetype_withStat_e5/checkpoint-10278', help='model to use')
    parser.add_argument('--reflect_model', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_autoui_google_e2/checkpoint-25606', help='model to use')

    parser.add_argument('--output_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/judge_f1_threetype_e5-qwen2_0109_drawbox_1224_judge_justbox_withStat_e1.json', help='dataset to use')

    return parser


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
    action = align_action(action, image_path, orig_width, orig_height)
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


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    torch.manual_seed(1234)
    # model_path =args.model

    prompt_reflection = "反思：这并不是您第一次尝试生成下一步动作，之前尝试的下一步动作都失败了。以下是一些之前尝试的下一步动作：\n{next_action}\n请注意，您现在处于轨迹的中间阶段。首先，您需要分析当前状态、已完成的动作和任务，与之前尝试的下一步动作进行对比。接着，您需要生成一个与之前所有下一步动作都不同的新动作。"
    prompt_judgment = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n{next_action}\n最终判断：下一步动作是否有助于完成任务? (yes or no)"

    # Ensure that the directory contains necessary files

    processor = AutoProcessor.from_pretrained("/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1217_ActionSpace_e3/checkpoint-6087/")

    reflect_model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.reflect_model, torch_dtype="auto", device_map="auto"
    )
    print(args.reflect_model)
    print(args.output_dir)
    ####################################
    base_path = args.dataset
    # base_image_path = args.imagepath
    output_path = args.output_dir
    output_dir = "/".join(output_path.split("/")[:-1])
    print("output_dir", output_dir)
    os.makedirs(output_dir, mode=511, exist_ok=True)
    all_data = []
    total_iou = 0
    total_f1 = 0
    count = 0

    root_dir = args.dataset
    json_dir = args.json_path
    output_path = args.output_dir
    total = 0
    iou_total = 0
    n = 0
    true_positive = 0
    false_positive = 0
    true_negative = 0
    false_negative = 0

    with open(json_dir, 'r', encoding='utf-8') as file:
        json_data = json.load(file)
    print("len(json_data)", len(json_data))

    output_dir = "/wqz/mnt/wuqinzhuo/Backtrack/dataset/Mobile3M_draw_box_merge_1217_1224_judge_all/"
    # data = {
    #     "image_id": meta_data_path,
    #     "question": question,
    #     "predict_answer": predicted_answer,
    #     "ground_truth" : output,
    #     "best_f1": f1_score,
    #     "average_f1": average_f1,
    # }
    dict1 = {}
    for entry in tqdm(json_data, desc="Processing JSON entries"):
        '''
        html_text=entry["question"]
        meta_data_path=entry["image_id"]
        if  "general_blip_test" in meta_data_path or "single_blip_test" in meta_data_path:
            image_path=meta_data_path.replace("meta_data.json", "image.png")
        else:
            image_path=meta_data_path.replace("meta_data.json", "image.png")
            image_path=image_path.replace("Auto-UI-main/blip","Auto-UI-main/t5")
        '''
        html_text = entry["html_text"]
        image_path = entry["image_path"]

        response = entry["predict answer"]
        output = entry["target answer"]
        response_judge = entry["judge"]

        html_text_input = "<image>" + html_text + "\n" + prompt_judgment.format(next_action=response)
        new_input = html_text_input.replace("\n最终判断：下一步动作是否有助于完成任务", "\n下一步动作造成的变化如下：<image>\n最终判断：下一步动作是否有助于完成任务")

        image_path = image_path.replace("/zk/corpus/arm_01", "/mnt/c3-corpus/arm_01")
        action = response[:]
        final_path = image_path[:]
        image = Image.open(image_path)
        orig_width, orig_height = image.size

        # final_path=draw_image_threetype(action,final_path,output_dir)
        final_path = draw_image_threetype_autoui_old(action, final_path, orig_width, orig_height)

        if response_judge == "no":
            reflect_Query = "<image>" + html_text + "\n" + prompt_reflection.format(next_action=predicted_answer)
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
            f1_score = evaluate_action(predicted_answer, output, orig_width, orig_height)
            if f1_score > 0.5:
                true_positive += 1
            else:
                false_positive += 1
            # print("html_text",html_text)
            print("response_judge", response_judge)
            print("predicted_answer", predicted_answer)
            print("response:", response)
            print("ground:", output)

            total += f1_score
            precision = true_positive / (true_positive + false_positive)
            n += 1
            print("[Action Accuracy]:", total / n)
            print("precision:", precision)
            print("n:", n)

            data = {
                "image_path": image_path,
                "html_text": html_text,
                "old answer": response,
                "predicted_answer": predicted_answer,
                "target answer": output,
                "judge": response_judge,
                "acc": f1_score,
                "Action Accuracy": total / n,
                "precision": precision,
                "n": n,
            }
            all_data.append(data)

        else:
            predicted_answer = response[:]
            print("response_judge", response_judge)

        # curr_path="_".join(eposide_path.split("_")[0:index+1])

        if len(all_data) % 1000 == 0:
            with open(output_path, "w", encoding='UTF-8') as fp:
                json.dump(all_data, fp, ensure_ascii=False, indent=4)
    with open(output_path, "w", encoding='UTF-8') as fp:
        json.dump(all_data, fp, ensure_ascii=False, indent=4)
