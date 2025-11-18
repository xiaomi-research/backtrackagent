from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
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
from torchvision.transforms.functional import InterpolationMode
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


# def gen_page_id(action_list):

def get_parser():
    parser = argparse.ArgumentParser(description="Agent for mobile phone")
    parser.add_argument('--temperature', type=float, default=0.1, help='temperature')
    parser.add_argument('--model', type=str, default='checkpoint603-mixture', help='model to use')
    # general
    parser.add_argument('--dataset', type=str, default='/zk/corpus/Auto-UI-main/dataset/blip/general_blip_test', help='dataset to use')
    parser.add_argument('--imagepath', type=str, default='/zk/corpus/Auto-UI-main/dataset/blip/general_blip_test', help='test json to use')
    # google
    # parser.add_argument('--dataset', type=str, default='/zk/corpus/Auto-UI-main/dataset/blip/google_apps_blip_test', help='dataset to use')
    # parser.add_argument('--imagepath', type=str, default='/zk/corpus/Auto-UI-main/dataset/t5/google_apps_blip_test', help='test json to use')
    # install
    # parser.add_argument('--dataset', type=str, default='/zk/corpus/Auto-UI-main/dataset/blip/install_blip_test', help='dataset to use')
    # parser.add_argument('--imagepath', type=str, default='/zk/corpus/Auto-UI-main/dataset/5/install_blip_test', help='test json to use')
    # web shopping
    # parser.add_argument('--dataset', type=str, default='/zk/corpus/Auto-UI-main/dataset/blip/web_shopping_blip_test', help='dataset to use')
    # parser.add_argument('--imagepath', type=str, default='/zk/corpus/Auto-UI-main/dataset/t5/web_shopping_blip_test', help='test json to use')
    # parser.add_argument('--imagepath', type=str, default='/zk/corpus/Auto-UI-main/dataset/t5/single_blip_test', help='test json to use')
    parser.add_argument('--output_dir', type=str, default='/zk/corpus/test_0722/result/auto-ui/AutoUI_box_mixture-google.json', help='dataset to use')

    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/test_0722/result/Mobile3M/Seen-1209-MobileVLM_0828_ActionSpace_e2.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/Seen_1212_reach_MobileVLM_0828_ActionSpace_e2.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/Seen_1217_reach_backtrack_MobileVLM_0828_ActionSpace_e2.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/Seen_1218_reach_qwen2_1217_ActionSpace_e3.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/Seen_1218_reach_qwen2_1219_ActionSpace_e3_noresize.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/Seen_1223_reach_backtrackWithscroll_qwen2_1217_ActionSpace_e3.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/qwen2_1224_ActionSpace_size2408_minlei_e2-reach.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/qwen2_1223_Resize_traceback_judgepair_reflect_e3-reach.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/qwen2_1223_Resize_traceback_judgepair_reflect_e3-reach_backtrack.json', help='dataset to use')

    # parser.add_argument('--json_dir', type=str, default='/zk/corpus/MobileGraph/Backtrack/MobileVLM/test/result/qwen2_1223_Resize_traceback_judgepair_reflect_e3-reach_reflection.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_reflection-e2-qwen2_1223_Resize_traceback_judgeall_reflect_e3.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgepair_reflect-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1226_sep_judge_pair_e2-qwen2_1226_sep_reflect_e2.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgeall_reflect-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1226_sep_judge_all_e2-qwen2_1226_sep_reflect_e2.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgepaire10_reflecte10-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1228_sep_judge_pair_e10-qwen2_1228_sep_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgealle1_reflecte10-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1228_sep_judge_all_e5-qwen2_1228_sep_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgealle4_reflecte10_backtrack-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1228_sep_judge_all_e5-qwen2_1228_sep_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_judgealle5_reflecte10_backtrack-qwen2_1224_ActionSpace_size2408_minlei_e2-qwen2_1228_sep_judge_all_e5-qwen2_1228_sep_reflect_e10.json', help='dataset to use')

    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_2generate_judgealle5_reflecte10_backtrack-qwen2_1231_2generate_judge_all_e5-qwen2_1231_2generate_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_drawJustbox_e4_reflecte10_backtrack-qwen2_draw_box_merge_1217_1224_judge_all_justbox_e5.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_drawThreetype_e4_reflecte10_backtrack-qwen2_draw_box_merge_1217_1224_judge_all_threetype_e5.json', help='dataset to use')

    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_0106_1224_judgealle5_reflecte10_backtrack-qwen2_0106_1224_judge_all_e5-qwen2_0106_1224_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_0106_1224_judgealle5_reflectnoWwrong5k_backtrack-qwen2_0106_1224_judge_all_e5-qwen2_0108_reflectnoWwrong_5k_e10.json', help='dataset to use')

    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_ablation_2generateJudge_1224reflect-qwen2_1231_2generate_judge_all_e5-qwen2_0106_1224_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_ablation_1224Judge_2generateReflect-qwen2_0106_1224_judge_all_e5-qwen2_1231_2generate_reflect_e10.json', help='dataset to use')
    # parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_ablation_1224Judge_reflectallWwrong25kE4-qwen2_0106_1224_judge_all_e5-qwen2_0108_reflectallWwrong_25k_e10.json', help='dataset to use')
    parser.add_argument('--json_dir', type=str, default='/wqz/mnt/wuqinzhuo/Backtrack/test/result/reach_ablation_1224Judge_reflectnoWwrong5kE10-qwen2_0106_1224_judge_all_e5-qwen2_0108_reflectnoWwrong_5k_e10.json', help='dataset to use')

    return parser


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    torch.manual_seed(1234)
    model_path = None
    if args.model == "checkpoint603-googleseperate":
        model_path = "/zk/corpus/ckpt/qwen_stage3_google_ckpt3300_e1_0608/checkpoint-800"
    elif args.model == "checkpoint603-installseperate":
        model_path = "/zk/corpus/ckpt/qwen_stage3_install_ckpt3300_e1_0609/checkpoint-500"
    elif args.model == "checkpoint603-mixture":
        model_path = "/zk/corpus/ckpt/qwen_stage3_4task_ckpt6000_e1_0603/checkpoint-1800"
    elif args.model == "Internvl":
        model_path = '/zk/corpus/open_source_model/InternVL'
    elif args.model == "checkpoint603-singleseperate":
        model_path = "/zk/corpus/ckpt/qwen_AutoUI_single_stage1ckpt4800_e6_0613/checkpoint-200"
    elif args.model == 'checkpoint603-qwenablation':
        model_path = "/zk/corpus/ckpt/qwen_stage3_4task_QwenVL_e1_0603/checkpoint-2400"
    elif args.model == 'checkpoint603-stage1ablation':
        model_path = "/zk/corpus/ckpt/qwen_AutoUI_4task_stage1ckpt4800_e1_0610/checkpoint-1300"
    elif args.model == 'checkpoint603-AutoUI_box-mix4task_e1':
        model_path = "/zk/corpus/ckpt/qwen_AutoUI_box_4task_ckpt3300_e1_0723"
    elif args.model == 'checkpoint603-AutoUI_box-general_e3':
        model_path = "/zk/corpus/ckpt/qwen_AutoUI_box_general_ckpt3300_e1_0724"
    # Ensure that the directory contains necessary files

    base_path = args.dataset
    base_image_path = args.imagepath
    json_path = args.json_dir

    output_list = []
    # episode_dirs = [episode_dir for episode_dir in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, episode_dir))]
    # # 使用 tqdm 显示进度条
    all_data = []
    with open(json_path) as fp:
        all_data = json.load(fp)

    total_iou = 0
    total_f1 = 0
    count = 0
    turn = 0

    old_eposide_path = ""
    ocr_list = []
    score_iou_list = []
    score_ocr_list = []
    predict_list = []
    ground_list = []
    chain_num = 0
    step_num = 0
    step_correct = 0
    step_iou_correct = 0
    step_ocr_correct = 0
    # ocr_step_correct=0
    chain_correct = 0
    chain_iou_correct = 0
    chain_ocr_correct = 0
    chain_has_correct = 0
    chain_both_correct = 0
    click_step = 0
    other_step = 0
    chain_laststep_wrong = 0
    chain_midstep_wrong = 0
    click_wrong = 0
    other_wrong = 0
    input_wrong = 0
    scroll_wrong = 0
    special_wrong = 0
    status_wrong = 0
    reaching_step = 0
    reaching_iou_step = 0
    reaching_ocr_step = 0
    operate_step = 0
    operate_iou_step = 0
    operate_ocr_step = 0
    chain_subtask_iou_correct = 0
    chain_subtask_ocr_correct = 0
    chain_subtask_both_correct = 0
    chain_subtask_has_correct = 0
    stat_step = 0
    stat_true_step = 0
    data_actions = {}
    data_dict = {}
    chain_reach_num = 0

    judge_yes_num = 0
    judge_no_num = 0
    judge_yes_correct_num = 0
    judge_no_correct_num = 0
    judge_yes_wrong_num = 0
    judge_no_wrong_num = 0
    judge_no_wrong_reflect_correct_num = 0
    judge_no_wrong_reflect_wrong_num = 0
    judge_no_correct_reflect_correct_num = 0
    judge_no_correct_reflect_wrong_num = 0

    dict_correctAction_wronglyJudge = {}
    for entry in tqdm(all_data):

        img_path = entry["image_path"]
        page_name = img_path.split("/")[-2]

        if page_name in data_dict:
            data_dict[page_name].append(entry)
            data_actions[page_name].append(entry['target answer'])
        else:
            data_dict[page_name] = [entry]
            data_actions[page_name] = [entry['target answer']]

    for page_name in data_dict:
        chain_list = data_dict[page_name]
        action_list = data_actions[page_name]
        chain_iou_flag = 1
        chain_ocr_flag = 1
        chain_iou_result = []
        chain_ocr_result = []

        chain_reach_flag = 0
        index = 0
        for data in chain_list:
            response = data['predict answer']
            output = data['target answer']

            assert output == action_list[index]
            iou_result = calculate_iou(response, output)
            ocr_result = calculate_ocr(response, output)
            step_num += 1
            step_iou_correct += iou_result
            step_ocr_correct += ocr_result
            if iou_result < 0.5:
                chain_iou_flag = 0
                chain_iou_result.append(False)
            else:
                chain_iou_result.append(True)
            if ocr_result < 0.5:
                chain_ocr_flag = 0
                chain_ocr_result.append(False)
            else:
                chain_ocr_result.append(True)
            if output.startswith("click"):
                click_step += 1
            else:
                other_step += 1
            index += 1

            if data["reach path"] == data["target path"]:
                chain_reach_flag = 1

            if data["judge"] == "yes":
                judge_yes_num += 1
                if iou_result > 0.5 and ocr_result > 0.5:
                    judge_yes_correct_num += 1
                    '''
                    print("###########################")
                    print("judge_yes_correct_num")
                    print(response)
                    print(output)
                    '''
                else:
                    judge_yes_wrong_num += 1
                    '''
                    print("###########################")
                    print("judge_yes_wrong_num")
                    print(response)
                    print(output)
                    '''
            if data["judge"] == "no":
                iou_result1 = calculate_iou(data["response old"], output)
                ocr_result1 = calculate_ocr(data["response old"], output)

                judge_no_num += 1
                if iou_result1 > 0.5 and ocr_result1 > 0.5:
                    judge_no_wrong_num += 1
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!1")
                    print("judge_no_wrong_num")
                    # print(data["html_text"])
                    print("response old", data["response old"])
                    print("predict answer", data["predict answer"])
                    print(data)
                    print(response)
                    print(output)
                    if iou_result > 0.5 and ocr_result > 0.5:
                        judge_no_wrong_reflect_correct_num += 1
                    else:
                        judge_no_wrong_reflect_wrong_num += 1
                    if data['response old'] not in dict_correctAction_wronglyJudge:
                        dict_correctAction_wronglyJudge[data['response old']] = 1
                    else:
                        dict_correctAction_wronglyJudge[data['response old']] += 1
                else:
                    judge_no_correct_num += 1
                    print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
                    print("judge_no_correct_num")
                    print(data["response old"])
                    print(response)
                    print(output)
                    if iou_result > 0.5 and ocr_result > 0.5:
                        judge_no_correct_reflect_correct_num += 1
                    else:
                        judge_no_correct_reflect_wrong_num += 1

        step_index_list = []
        for index in range(len(action_list)):
            action_res = action_list[index]
            if action_res.startswith("click"):
                if len(step_index_list) == 0:
                    step_index_list.append(["click", index])
                else:
                    if step_index_list[-1][0] == "click":
                        step_index_list[-1].append(index)
                    else:
                        step_index_list.append(["click", index])
            elif action_res.startswith("STAT"):
                step_index_list.append(["STAT", index])
            else:
                if len(step_index_list) == 0:
                    step_index_list.append(["other", index])
                else:
                    if step_index_list[-1][0] == "other":
                        step_index_list[-1].append(index)
                    else:
                        step_index_list.append(["other", index])

        reaching_iou_flag = True
        reaching_ocr_flag = True
        operate_iou_flag = True
        operate_ocr_flag = True
        stat_flag = True
        for x in step_index_list:
            if x[0] == "click":
                for i in range(x[1], x[-1] + 1, 1):
                    if not chain_iou_result[i]:
                        reaching_iou_flag = False
                        operate_iou_flag = False
                        stat_flag = False
                    if not chain_ocr_result[i]:
                        reaching_ocr_flag = False
                        operate_ocr_flag = False
                        stat_flag = False
                reaching_step += 1
                if reaching_iou_flag:
                    reaching_iou_step += 1
                if reaching_ocr_flag:
                    reaching_ocr_step += 1
            elif x[0] == "other":
                for i in range(x[1], x[-1] + 1, 1):
                    if not chain_iou_result[i]:
                        reaching_iou_flag = False
                        operate_iou_flag = False
                        stat_flag = False
                    if not chain_ocr_result[i]:
                        reaching_ocr_flag = False
                        operate_ocr_flag = False
                        stat_flag = False
                operate_step += 1
                if operate_iou_flag:
                    operate_iou_step += 1
                if operate_ocr_flag:
                    operate_ocr_step += 1
            elif x[0] == "STAT":
                for i in range(x[1], x[-1] + 1, 1):
                    if not chain_iou_result[i]:
                        stat_flag = False
                stat_step += 1
                if stat_flag:
                    stat_true_step += 1

        if reaching_iou_flag and operate_iou_flag:
            chain_subtask_iou_correct += 1
        if reaching_ocr_flag and operate_ocr_flag:
            chain_subtask_ocr_correct += 1
        if reaching_iou_flag and operate_iou_flag:
            if reaching_ocr_flag and operate_ocr_flag:
                chain_subtask_both_correct += 1
            chain_subtask_has_correct += 1
        elif reaching_ocr_flag and operate_ocr_flag:
            chain_subtask_has_correct += 1

        if chain_iou_flag == 1:
            chain_iou_correct += 1
        if chain_ocr_flag == 1:
            chain_ocr_correct += 1
        if chain_iou_flag == 1 and chain_ocr_flag == 1:
            chain_both_correct += 1
        if chain_iou_flag == 1 or chain_ocr_flag == 1:
            chain_has_correct += 1
        chain_num += 1
        if chain_reach_flag == 1:
            chain_reach_num += 1
        if chain_num % 400 == 0:
            print(data_actions[page_name])
            for x in step_index_list:
                print(x)
            print(chain_iou_result)
            print(chain_ocr_result)
            print(reaching_iou_flag)
            print(reaching_ocr_flag)
            print(operate_iou_flag)
            print(operate_ocr_flag)

    output_list.append("chain_iou_correct,chain_ocr_correct, chain_both_correct, chain_has_correct")
    output_list.extend([round(float(chain_iou_correct) / chain_num, 4), round(float(chain_ocr_correct) / chain_num, 4),
        round(float(chain_both_correct) / chain_num, 4), round(float(chain_has_correct) / chain_num, 4)])

    output_list.append("step_iou_correct,step_ocr_correct")
    output_list.extend([round(float(step_iou_correct) / step_num, 4), round(float(step_ocr_correct) / step_num, 4)])

    output_list.append("step num, chain num,chain_reach_correct")
    output_list.extend([step_num, chain_num])
    # output_list.append("")
    output_list.extend([round(float(chain_reach_num) / chain_num, 4)])

    output_list.append("judge_pre, judge_recall,judge_f1, judge_yes_num,judge_no_num")
    precision = round(float(judge_no_correct_num) / (judge_no_correct_num + judge_no_wrong_num), 4)
    recall = round(float(judge_no_correct_num) / (judge_yes_wrong_num + judge_no_correct_num), 4)
    f1_score = round(2 * precision * recall / (precision + recall), 4)

    output_list.extend([precision, recall, f1_score])
    output_list.extend([round(float(judge_no_correct_reflect_correct_num + judge_no_wrong_reflect_correct_num) / (judge_no_correct_reflect_correct_num + judge_no_correct_reflect_wrong_num + judge_no_wrong_reflect_correct_num + judge_no_wrong_reflect_wrong_num), 4)])

    output_list.extend([judge_yes_num, judge_no_num])
    output_list.extend([judge_yes_correct_num, judge_no_correct_num, judge_yes_wrong_num, judge_no_wrong_num])

    output_list.extend([judge_no_correct_reflect_correct_num, judge_no_correct_reflect_wrong_num, judge_no_wrong_reflect_correct_num, judge_no_wrong_reflect_wrong_num])

    for str_ in output_list:
        print(str_)

    # print("#######################")
    # print(dict_correctAction_wronglyJudge)
    a = sorted(dict_correctAction_wronglyJudge.items(), key=lambda x: x[1])
    # for x in a:
    print(a[-2])
    print(a[-1])
    count = 0
    for x in dict_correctAction_wronglyJudge:
        count += dict_correctAction_wronglyJudge[x]
    print("total num", count)
