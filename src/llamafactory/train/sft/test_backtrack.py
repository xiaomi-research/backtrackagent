# Copyright 2024 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

# from action_space_check import *


# import xml.etree.ElementTree as ET
import defusedxml.ElementTree as ET
from anytree import Node
from tqdm import tqdm
import random
import re
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from transformers.generation import GenerationConfig


def load_dict(path):
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        data_dict = json.loads(data)
        return data_dict


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data


def parse_xml_to_anytree(xml_code):
    root = ET.fromstring(xml_code)

    def build_anytree(node, element, child_index, seen_elements, counter):
        element_type = element.tag
        # print(element_type)
        # Generate a unique key for the element based on its attributes
        element_key = (
            element_type,
            element.get('resource-id', ''),
            #  content-desc， text兼容问题
            element.get('content-desc', ''),
            element.get('text', ''),
            element.get('clickable', ''),
            element.get('scrollable', ''),
            element.get('package', ''),
            element.get('class', ''),
            element.get('displayed', ''),
            element.get('bounds', ''),
        )
        seen_elements.add(element_key)

        # 检查是否有儿子节点
        is_leaf = not bool(list(element))

        # 检查 text 和 content-desc 是否至少有一个为真
        has_text = bool(element.get('text'))
        has_content_desc = bool(element.get('content-desc'))

        visible = has_text or has_content_desc or 'button' in element_type.lower() or 'edittext' in element.tag.lower()

        leaf_id = counter[0]  # 使用计数器作为 leaf_id
        counter[0] += 1  # 递增计数器

        anytree_node = Node(element_type, parent=node, type=element_type, visible=visible, leaf_id=leaf_id,
                            resource_id=element.get('resource-id'), content_desc=element.get('content-desc'),
                            text=element.get('text'), clickable=element.get('clickable'), is_leaf=is_leaf,
                            scrollable=element.get('scrollable'), package=element.get('package'),
                            class_label=element.get('class'), displayed=element.get('displayed'),
                            bounds=element.get('bounds'))

        for idx, child in enumerate(element):
            # print(idx)
            build_anytree(anytree_node, child, idx, seen_elements, counter)

    is_root_leaf = not bool(list(root))

    anytree_root = Node(root.tag, type=root.tag, visible=True, leaf_id=0,  # 初始计数器为 0
                        resource_id=root.get('resource-id'), content_desc=root.get('content-desc'),
                        text=root.get('text'), clickable=root.get('clickable'),
                        is_leaf=is_root_leaf, scrollable=root.get('scrollable'), package=root.get('package'),
                        class_label=root.get('class'), displayed=root.get('displayed'), bounds=root.get('bounds'))

    seen_elements = set()
    counter = [1]  # 使用列表来存储计数器的值，以便在递归中共享

    for idx, child in enumerate(root):
        # print("out",idx)
        build_anytree(anytree_root, child, idx, seen_elements, counter)

    return anytree_root


def any_tree_to_html(node, layer, clickable_label):
    """Turns an AnyTree representation of view hierarchy into HTML.
    Args:
    node: an AnyTree node.
    layer: which layer is the node in.

    Returns:
    results: output HTML.
    """
    results = ''
    if 'ImageView' in node.type:
        node_type = 'img'
    elif 'IconView' in node.type:
        node_type = 'img'
    elif 'Button' in node.type:
        node_type = 'button'
    elif 'Image' in node.type:
        node_type = 'img'
    elif 'MenuItemView' in node.type:
        node_type = 'button'
    elif 'EditText' in node.type:
        node_type = 'input'
    elif 'TextView' in node.type:
        node_type = 'p'
    else:
        node_type = 'div'

    if node.clickable == "true":
        clickable_label = "true"
    elif clickable_label == "true":
        node.clickable = "true"
    if node.text:
        node.text = node.text.replace('\n', '')
    if node.content_desc:
        node.content_desc = node.content_desc.replace('\n', '')

    #  or node.class_label == 'android.widget.EditText'
    if node.is_leaf and node.visible:
        html_close_tag = node_type
        if node.scrollable == "true":
            html_close_tag = node_type
            results = '<{}{}{}{}{}{}{}{}> {} </{}>\n'.format(
                node_type,
                ' id="{}"'.format(node.resource_id)
                if node.resource_id
                else '',
                ' package="{}"'.format(node.package)
                if node.package
                else '',

                ' class="{}"'.format(''.join(node.class_label))
                if node.class_label
                else '',
                ' description="{}"'.format(node.content_desc) if node.content_desc else '',
                ' clickable="{}"'.format(node.clickable) if node.clickable else '',
                ' scrollable="{}"'.format(node.scrollable) if node.scrollable else '',
                ' bounds="{}"'.format(node.bounds) if node.bounds else '',
                '{}'.format(node.text) if node.text else '',
                html_close_tag,
            )
        else:
            results = '<{}{}{}{}{}{}{}> {} </{}>\n'.format(
                node_type,
                ' id="{}"'.format(node.resource_id)
                if node.resource_id
                else '',
                ' package="{}"'.format(node.package)
                if node.package
                else '',

                ' class="{}"'.format(''.join(node.class_label))
                if node.class_label
                else '',

                ' description="{}"'.format(node.content_desc) if node.content_desc else '',
                ' clickable="{}"'.format(node.clickable) if node.clickable else '',
                ' bounds="{}"'.format(node.bounds) if node.bounds else '',
                '{}'.format(node.text) if node.text else '',
                html_close_tag,
            )

    else:
        if node.scrollable == "true":
            html_close_tag = node_type
            results = '<{}{}{}{}{}{}{}> {} </{}>\n'.format(
                node_type,
                ' id="{}"'.format(node.resource_id)
                if node.resource_id
                else '',

                ' class="{}"'.format(''.join(node.class_label))
                if node.class_label
                else '',

                ' descript  ion="{}"'.format(node.content_desc) if node.content_desc else '',
                ' clickable="{}"'.format(node.clickable) if node.clickable else '',
                ' scrollable="{}"'.format(node.scrollable) if node.scrollable else '',
                ' bounds="{}"'.format(node.bounds) if node.bounds else '',

                '{}'.format(node.text) if node.text else '',
                html_close_tag,
            )
        for child in node.children:
            results += any_tree_to_html(child, layer + 1, clickable_label)

    return results


def box_actions_generate(html, xml):
    # 初始化列表
    inputs = []
    icons = []
    bounds = []
    anytree_root = parse_xml_to_anytree(xml)
    new_html = any_tree_to_html(anytree_root, 0, None)
    # print(html)
    # print(new_html)
    # 分割HTML内容为逐行处理
    lines1 = html.strip().split('\n')
    lines2 = new_html.strip().split('\n')
    html2action = {}

    # 遍历每一行HTML
    for line, line2 in zip(lines1, lines2):
        # 处理输入框
        count = 1
        '''
        if line=="<input id=\"com.anjuke.android.app:id/send_msg_edit_text\" package=\"com.anjuke.android.app\" class=\"android.widget.EditText\" clickable=\"true\">  </input>":
            print("*************")
            print(line)
            print(line2)
        '''

        if '<input' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
            else:
                print(line2)
                print(line)
            if text_match:  # 确保找到匹配项
                text = text_match.group(1).strip()
            else:
                text = None
            if text is not None:
                if text != ' ':
                    inputs.append(f"input(<ref>{text}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{text}</ref><box>{bounds_text}</box>"] = line
                    # continue
                else:
                    inputs.append(f"input(<ref>第{count}个空白输入框</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>第{count}个空白输入框</ref><box>{bounds_text}</box>"] = line
                    count += 1
                    # continue

        # 处理可点击元素
        if 'clickable="true"' in line:
            text_match = re.search(r'">\s*([^<]+)\s*<', line)
            # text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()

            if '<input' in line:
                key_list = list(html2action.keys())[:]
                for key in key_list:
                    if html2action[key] == line:
                        icons.append(f"click({key})")
                        html2action[f"click({key})"] = line

            if text_match:
                text = text_match.group(1).strip()
                if text and text != ' ':
                    icons.append(f"click(<ref>{text}</ref><box>{bounds_text}</box>)")
                    html2action[f"click(<ref>{text}</ref><box>{bounds_text}</box>)"] = line

                    continue

            alt_match = re.search(r'description="([^"]+)"', line)
            if alt_match:
                alt = alt_match.group(1).strip()
                if alt and alt != ' ':
                    icons.append(f"click(<ref>{alt}</ref><box>{bounds_text}</box>)")
                    html2action[f"click(<ref>{alt}</ref><box>{bounds_text}</box>)"] = line
                    continue

            id_match = re.search(r'id="([^"]+)"', line)
            if id_match:
                id_str = id_match.group(1).strip()
                if id_str and id_str != ' ':
                    icons.append(f"click(<ref>{id_str}</ref><box>{bounds_text}</box>)")
                    html2action[f"click(<ref>{id_str}</ref><box>{bounds_text}</box>)"] = line
                    continue
            # class_match = re.search(r'class="([^"]+)"', answer)

        # 处理可滚动元素
        if 'scrollable="true"' in line:
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                scroll_actions = [
                    f"scroll(<box>{bounds_text}</box>,up)",
                    f"scroll(<box>{bounds_text}</box>,down)",
                    f"scroll(<box>{bounds_text}</box>,left)",
                    f"scroll(<box>{bounds_text}</box>,right)"
                ]
                bounds.extend(scroll_actions)
                for action in scroll_actions:
                    html2action[action] = bounds_text

    # 生成action space
    return icons, inputs, bounds, html2action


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


def backtrack(response, output, output_dir_path, eposide_path, curr_path, all_action_id, data_all2unique, current_text_list):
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
    try:
        long_action1 = process_short_action_long_action(response, html2action_before)
    except BaseException:
        return True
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


processor = AutoProcessor.from_pretrained("/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1217_ActionSpace_e3/checkpoint-6087/")
judge_model = Qwen2VLForConditionalGeneration.from_pretrained(
       "/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0109_drawbox_1224_judge_threetype_withStat_e5/checkpoint-10278", torch_dtype="auto"
)
judge_model.cuda()

image_list = ['/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_2_75_964_1107_16461/anjuke0_2-screen.png']
generated = ['click(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)']
response = generated[0]
html_text = "你可以使用的动作为：click(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)\nclick(<ref>在售楼盘</ref><box>[172,530][276,560]</box>)\nclick(<ref>最新取证</ref><box>[308,530][412,560]</box>)\nclick(<ref>已开盘</ref><box>[457,530][535,560]</box>)\nclick(<ref>小面积</ref><box>[593,530][671,560]</box>)\nscroll(<box>[0,572][720,836]</box>,up)\nscroll(<box>[0,572][720,836]</box>,down)\nscroll(<box>[0,572][720,836]</box>,left)\nscroll(<box>[0,572][720,836]</box>,right)\nclick(<ref>购房资格</ref><box>[40,652][136,685]</box>)\nclick(<ref>房贷计算</ref><box>[176,652][272,685]</box>)\nclick(<ref>贷款比例</ref><box>[312,652][408,685]</box>)\nclick(<ref>地图找房</ref><box>[448,652][544,685]</box>)\nclick(<ref>Image</ref><box>[646,576][674,600]</box>)\nclick(<ref>开盘日历</ref><box>[584,652][680,685]</box>)\nclick(<ref>我要装修</ref><box>[40,785][136,816]</box>)\nclick(<ref>免费验房</ref><box>[176,785][272,816]</box>)\nclick(<ref>Image</ref><box>[374,709][402,733]</box>)\nclick(<ref>区域热度</ref><box>[312,785][408,816]</box>)\nclick(<ref>Image</ref><box>[510,709][538,733]</box>)\nclick(<ref>购房政策</ref><box>[448,785][544,816]</box>)\nclick(<ref>购房指南</ref><box>[584,785][680,816]</box>)\nclick(<ref>住建部长：支持不同所有制房企合理融资需求</ref><box>[208,884][630,932]</box>)\nscroll(<box>[0,968][720,1184]</box>,up)\nscroll(<box>[0,968][720,1184]</box>,down)\nscroll(<box>[0,968][720,1184]</box>,left)\nscroll(<box>[0,968][720,1184]</box>,right)\nclick(<ref>楼盘热榜</ref><box>[336,987][516,1015]</box>)\nclick(<ref>大家都在看的热门盘</ref><box>[308,1019][516,1047]</box>)\nclick(<ref>特价房专区</ref><box>[336,1085][516,1113]</box>)\nclick(<ref>限时抢 好房源优惠价</ref><box>[308,1117][516,1145]</box>)\nclick(<ref>活动优惠</ref><box>[336,1183][516,1184]</box>)\nclick(<ref>视频看房</ref><box>[588,987][720,1015]</box>)\nclick(<ref>实地拍摄 真实保障</ref><box>[560,1019][720,1047]</box>)\nclick(<ref>3D售楼处</ref><box>[588,1085][720,1113]</box>)\nclick(<ref>看房黑科技</ref><box>[560,1117][720,1145]</box>)\nclick(<ref>开年特惠季</ref><box>[588,1183][720,1184]</box>)\nclick(<ref>nothing</ref><box>[20,60][80,132]</box>)\nclick(<ref>地图</ref><box>[546,67][630,125]</box>)\nclick(<ref>nothing</ref><box>[640,66][700,126]</box>)\nclick(<ref>21</ref><box>[664,66][700,96]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[40,148][680,220]</box>,)\nclick(<ref>请输入楼盘名或地址</ref><box>[40,148][680,220]</box>)\n你需要完成如下任务：帮我查找并浏览最新取得预售许可的新房楼盘，并搜索具体的房地产信息。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\n"

prompt_judgment = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n{next_action}\n最终判断：下一步动作是否有助于完成任务? (yes or no)"

messages_judge = [{"role": "user",
    "content": [
        {"type": "image", "image": image_list[0], },
        {"type": "text", "text": "<image>" + html_text + "\n" + prompt_judgment.format(next_action=response)},
        ], }]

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
generated_ids_judge = judge_model.generate(**inputs_judge, max_new_tokens=256)

# generated_ids_judge = self.judge_model.generate(**inputs_judge, max_new_tokens=256)
# generated_ids_judge_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(generate_inputs.input_ids, generated_ids_judge)]
output_text_judge = processor.batch_decode(
    generated_ids_judge, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
response_judge = output_text_judge[0]
print("response_judge", response_judge)


app_parameters = load_json("/wqz/mnt/wuqinzhuo/Backtrack/test/app_parameters.json")
app_parameters_dict = {}

for temp_json in app_parameters["data"]:
    app_parameters_dict[temp_json["name_en"]] = [temp_json["adb"], temp_json["text"]]

all_action_id_dict = {}
dir_list = os.listdir("/mnt/c3-corpus/arm_01/")

for dir_name in dir_list:
    name_en = dir_name.split("_")[0]
    data_output_path = "/mnt/c3-corpus/arm_01/" + dir_name
    if os.path.exists(data_output_path + "/all_action_id.json"):
        all_action_id = load_dict(data_output_path + "/all_action_id.json")
        data_all2unique = load_dict(data_output_path + "/data_all2unique.json")
        all_action_id_dict[name_en] = [all_action_id, data_all2unique]

image_list = ['/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_2_75_964_1107_16461/anjuke0_2-screen.png']
generated = ['click(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)']
after_text = ['click(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)']

image_list = ['/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_2_936_1686_6846/anjuke0_2_936_1686-screen.png']
generated = ['scroll(<box>[0,436][720,1184]</box>,up)']
after_text = ['scroll(<box>[0,436][720,1184]</box>,up)']


image_list = ['/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_2_936_965_1107/anjuke0_2_936_965-screen.png']
generated = ['click(<ref>nothing</ref><box>[546,66][606,126]</box>)']
after_text = ['click(<ref>nothing</ref><box>[546,66][606,126]</box>)']

# image_list=['/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_27_337_1070/anjuke0_27_337-screen.png']
# generated=["input(<ref></ref><box>[102,1084][546,1164]</box>,  '房地产信息')"]
# ground=["input(<ref></ref><box>[102,1084][546,1164]</box>,  '房地产信息')"]
response = generated[0]
image_path = image_list[0]
output_dir_path = "/".join(image_path.split("/")[:-1])
data_output_path = "/".join(image_path.split("/")[:-2])
eposide_path = image_path.split("/")[-2]
curr_path = image_path.split("/")[-1].split("-screen")[0]
next_path = image_path.split("/")[-1].split("-screen")[0]

name_en = curr_path.split("0")[0]
all_action_id = all_action_id_dict[name_en][0]
data_all2unique = all_action_id_dict[name_en][1]
keyword_list = app_parameters_dict[name_en][1]
backtrack_flag = backtrack(response, after_text[0], output_dir_path, eposide_path, curr_path, all_action_id, data_all2unique, keyword_list)
print(backtrack_flag)
