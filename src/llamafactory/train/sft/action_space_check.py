# from transformers.generation import GenerationConfig
# import torch
import psutil
import re
import os
import numpy as np
from tqdm import tqdm
import json
import argparse
# from test_515_prompt import *
# from gpt import *
# from sklearn.metrics import f1_score
# import torchvision.transforms as T
from PIL import Image
import csv
import time
from datetime import datetime
# from torchvision.transforms.functional import InterpolationMode
# import xml.etree.ElementTree as ET
import defusedxml.ElementTree as ET
from anytree import Node
from tqdm import tqdm
import random
# from action_space_check import *
width = 720
height = 1280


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
            results = '<{}{}{}{}{}{}> {} </{}>\n'.format(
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


def any_tree_to_html_box(node, layer, clickable_label):
    """Turns an AnyTree representation of view hierarchy into HTML.
    Args:
    node: an AnyTree node.
    layer: which layer is the node in.

    Returns:
    results: output HTML.
    """
    # print(node)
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
            results += any_tree_to_html_box(child, layer + 1, clickable_label)

    return results


import re


def normalize_scroll_bounds(action_res, image):
    width, height = image.size
    # 匹配 `scroll(([x1, y1], [x2, y2]))` 格式
    match = re.search(r'scroll\(\(\[([0-9]+),\s*([0-9]+)\],\s*\[([0-9]+),\s*([0-9]+)\]\)\)', action_res)

    if match:
        # 提取并转换为整数
        x1, y1, x2, y2 = map(int, match.groups())

        # 归一化每个坐标并格式化到三位小数
        normalized_x1 = f'{x1 / width:.3f}'
        normalized_y1 = f'{y1 / height:.3f}'
        normalized_x2 = f'{x2 / width:.3f}'
        normalized_y2 = f'{y2 / height:.3f}'

        # 以字符串格式返回归一化后的坐标
        normalized_bounds_text = f'scroll(([{normalized_x1}, {normalized_y1}], [{normalized_x2}, {normalized_y2}]))'
        return normalized_bounds_text
    else:
        return action_res  # 无法匹配格式则返回 None


def normalize_bounds(bounds_text, height, width):
    coords = re.findall(r'\[([0-9]+),([0-9]+)\]', bounds_text)
    if coords:
        # 将坐标转换为整数并归一化，同时存储为文本格式
        normalized_coords = []
        for x, y in coords:
            x, y = int(x), int(y)
            normalized_x = x / width
            normalized_y = y / height
            normalized_coords.append(f'[{normalized_x:.3f},{normalized_y:.3f}]')  # 格式化到小数点后三位

        # 将归一化后的坐标转换为文本格式
        normalized_bounds_text = ''.join(normalized_coords)
    return normalized_bounds_text


def box_actions_generate_normal(html, xml, current_text_list, image):
    # 初始化列表
    inputs = []
    icons = []
    bounds = []
    anytree_root = parse_xml_to_anytree(xml)
    new_html = any_tree_to_html_box(anytree_root, 0, None)
    # print(new_html)
    # 分割HTML内容为逐行处理
    lines1 = html.strip().split('\n')
    lines2 = new_html.strip().split('\n')
    html2action = {}
    width, height = image.size

    # 遍历每一行HTML
    for line, line2 in zip(lines1, lines2):
        # 处理输入框
        count = 1
        if '<input' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                # 提取坐标对
                bounds_text = normalize_bounds(bounds_text, height, width)
            if text_match:  # 确保找到匹配项
                text = text_match.group(1).strip()
            else:
                text = None
            if text.strip():
                for temp_text in current_text_list:
                    if f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})"] = line
                # continue
            else:
                for temp_text in current_text_list:
                    if f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(空白输入框, <box>{bounds_text}</box>, {temp_text})"] = line
                count += 1
                # continue

        # 处理可点击元素
        if 'clickable="true"' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            alt_match = re.search(r'description="([^"]+)"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                bounds_text = normalize_bounds(bounds_text, height, width)
            if text_match:
                text = text_match.group(1).strip()
                # print(f"clickable: {text}")
                if text:
                    icons.append(f"click(<ref>{text}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{text}</ref><box>{bounds_text}</box>"] = line
                else:
                    icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                    html2action[f"<ref></ref><box>{bounds_text}</box>"] = line

                    # continue
            elif alt_match:
                alt = alt_match.group(1).strip()
                if alt and alt != ' ':
                    icons.append(f"click(<ref>{alt}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{alt}</ref><box>{bounds_text}</box>"] = line
                    # continue
                else:
                    icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                    html2action[f"<ref></ref><box>{bounds_text}</box>"] = line
            else:
                icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                html2action[f"<ref></ref><box>{bounds_text}</box>"] = line
        # 处理可滚动元素
        if 'scrollable="true"' in line:
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                normal_bounds_text = normalize_bounds(bounds_text, height, width)
                scroll_actions = [
                    f"scroll(<box>{normal_bounds_text}</box>,up)",
                    f"scroll(<box>{normal_bounds_text}</box>,down)",
                    f"scroll(<box>{normal_bounds_text}</box>,left)",
                    f"scroll(<box>{normal_bounds_text}</box>,right)"
                ]
                bounds.extend(scroll_actions)
                html2action[f"<box>{normal_bounds_text}</box>"] = bounds_text

    # 生成action space
    return icons, inputs, bounds, html2action


def box_actions_generate(html, xml, current_text_list):
    # 初始化列表
    inputs = []
    icons = []
    bounds = []
    anytree_root = parse_xml_to_anytree(xml)
    new_html = any_tree_to_html_box(anytree_root, 0, None)
    # print(new_html)
    # 分割HTML内容为逐行处理
    lines1 = html.strip().split('\n')
    lines2 = new_html.strip().split('\n')
    html2action = {}
    # height, width = image.size

    # 遍历每一行HTML
    for line, line2 in zip(lines1, lines2):
        # 处理输入框
        count = 1
        if '<input' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
            if text_match:  # 确保找到匹配项
                text = text_match.group(1).strip()
            else:
                text = None
            if text.strip():
                for temp_text in current_text_list:
                    if f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})"] = line
                # continue
            else:
                for temp_text in current_text_list:
                    if f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(空白输入框, <box>{bounds_text}</box>, {temp_text})"] = line
                count += 1
                # continue

        # 处理可点击元素
        if 'clickable="true"' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            alt_match = re.search(r'description="([^"]+)"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
            if text_match:
                text = text_match.group(1).strip()
                if text and text != ' ':
                    icons.append(f"click(<ref>{text}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{text}</ref><box>{bounds_text}</box>"] = line

                    # continue
            elif alt_match:
                alt = alt_match.group(1).strip()
                if alt and alt != ' ':
                    icons.append(f"click(<ref>{alt}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{alt}</ref><box>{bounds_text}</box>"] = line
                    # continue
            else:
                icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                html2action[f"<ref></ref><box>{bounds_text}</box>"] = line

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
                html2action[f"<box>{bounds_text}</box>"] = bounds_text

    # 生成action space
    return icons, inputs, bounds, html2action


def box_actions_generate_1(html, xml, current_text_list):  # 专门为short action设计的映射格式。
    # 初始化列表
    inputs = []
    icons = []
    bounds = []
    anytree_root = parse_xml_to_anytree(xml)
    new_html = any_tree_to_html_box(anytree_root, 0, None)
    # print(new_html)
    # 分割HTML内容为逐行处理
    lines1 = html.strip().split('\n')
    lines2 = new_html.strip().split('\n')
    html2action = {}
    # print(new_html)

    # 遍历每一行HTML
    for line, line2 in zip(lines1, lines2):
        # 处理输入框
        count = 1
        if '<input' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
            if text_match:  # 确保找到匹配项
                text = text_match.group(1).strip()
            else:
                text = None
            if text.strip():
                for temp_text in current_text_list:
                    if f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})"] = line
                # continue
            else:
                for temp_text in current_text_list:
                    if f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(空白输入框, <box>{bounds_text}</box>, {temp_text})"] = line
                count += 1
                # continue

        # 处理可点击元素
        if 'clickable="true"' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            alt_match = re.search(r'description="([^"]+)"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
            if text_match:
                text = text_match.group(1).strip()
                if text and text != ' ':
                    icons.append(f"click(<ref>{text}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{text}</ref><box>{bounds_text}</box>"] = line

                    # continue
            elif alt_match:
                alt = alt_match.group(1).strip()
                if alt and alt != ' ':
                    icons.append(f"click(<ref>{alt}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{alt}</ref><box>{bounds_text}</box>"] = line
                    # continue
            else:
                icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                html2action[f"<ref></ref><box>{bounds_text}</box>"] = line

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


def box_actions_generate_normal_1(html, xml, current_text_list, image):  # 专门为short action设计的映射格式。
    # 初始化列表
    inputs = []
    icons = []
    bounds = []
    anytree_root = parse_xml_to_anytree(xml)
    new_html = any_tree_to_html_box(anytree_root, 0, None)
    # print("html", html)
    # print(new_html)
    # 分割HTML内容为逐行处理
    lines1 = html.strip().split('\n')
    lines2 = new_html.strip().split('\n')
    html2action = {}
    # print(new_html)
    width, height = image.size
    # 遍历每一行HTML
    for line, line2 in zip(lines1, lines2):
        # 处理输入框
        count = 1
        if '<input' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                bounds_text = normalize_bounds(bounds_text, height, width)
            if text_match:  # 确保找到匹配项
                text = text_match.group(1).strip()
            else:
                text = None
            if text.strip():
                for temp_text in current_text_list:
                    if f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(<ref>{text}</ref><box>{bounds_text}</box>, {temp_text})"] = line
                # continue
            else:
                for temp_text in current_text_list:
                    if f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})" not in inputs:
                        inputs.append(f"input(空白输入框, <box>{bounds_text}</box>, {temp_text})")
                        html2action[f"(空白输入框, <box>{bounds_text}</box>, {temp_text})"] = line
                count += 1
                # continue

        # 处理可点击元素
        if 'clickable="true"' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            alt_match = re.search(r'description="([^"]+)"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                bounds_text = normalize_bounds(bounds_text, height, width)
            if text_match:
                text = text_match.group(1).strip()
                # print(f"clickable: {text}")
                if text:
                    icons.append(f"click(<ref>{text}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{text}</ref><box>{bounds_text}</box>"] = line
                else:
                    icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                    html2action[f"<ref></ref><box>{bounds_text}</box>"] = line

                    # continue
            elif alt_match:
                alt = alt_match.group(1).strip()
                if alt and alt != ' ':
                    icons.append(f"click(<ref>{alt}</ref><box>{bounds_text}</box>)")
                    html2action[f"<ref>{alt}</ref><box>{bounds_text}</box>"] = line
                    # continue
                else:
                    icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                    html2action[f"<ref></ref><box>{bounds_text}</box>"] = line
            else:
                icons.append(f"click(<ref></ref><box>{bounds_text}</box>)")
                html2action[f"<ref></ref><box>{bounds_text}</box>"] = line

        # 处理可滚动元素
        if 'scrollable="true"' in line:
            # bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line)
            # if bounds_match:  # 确保找到匹配项
            #     bounds_text = bounds_match.group(1).strip()
            #     bounds_text = normalize_bounds(bounds_text, height, width)
            #     scroll_actions = [
            #         f"scroll(<box>{bounds_text}</box>,up)",
            #         f"scroll(<box>{bounds_text}</box>,down)",
            #         f"scroll(<box>{bounds_text}</box>,left)",
            #         f"scroll(<box>{bounds_text}</box>,right)"
            #     ]
            #     bounds.extend(scroll_actions)
            #     for action in scroll_actions:
            #         html2action[action] = bounds_text
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                normal_bounds_text = normalize_bounds(bounds_text, height, width)
                scroll_actions = [
                    f"scroll(<box>{normal_bounds_text}</box>,up)",
                    f"scroll(<box>{normal_bounds_text}</box>,down)",
                    f"scroll(<box>{normal_bounds_text}</box>,left)",
                    f"scroll(<box>{normal_bounds_text}</box>,right)"
                ]
                bounds.extend(scroll_actions)
                html2action[f"<box>{normal_bounds_text}</box>"] = bounds_text

    # 生成action space
    return icons, inputs, bounds, html2action


def actions_generate(html, xml, current_action_list):
    # 初始化列表
    inputs = []
    icons = []
    bounds = []
    anytree_root = parse_xml_to_anytree(xml)
    new_html = any_tree_to_html(anytree_root, 0, None)
    # 分割HTML内容为逐行处理
    lines1 = html.strip().split('\n')
    lines2 = new_html.strip().split('\n')
    html2action = {}

    # 遍历每一行HTML
    for line, line2 in zip(lines1, lines2):
        # 处理输入框
        count = 1
        if '<input' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
            if text_match:  # 确保找到匹配项
                text = text_match.group(1)
            else:
                text = None
            if text:
                if text != ' ':
                    inputs.append(f"input(带有文本{text}的输入框, {bounds_text})")
                    html2action[f"带有文本{text}的输入框, {bounds_text}"] = line
                    continue
                else:
                    inputs.append(f"input(第{count}个空白输入框, {bounds_text})")
                    html2action[f"第{count}个空白输入框, {bounds_text}"] = line
                    count += 1
                    continue

        # 处理可点击元素
        if 'clickable="true"' in line:
            text_match = re.search(r'>\s*([^<>]+)\s*<', line)
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line2)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
            if text_match:
                text = text_match.group(1).strip()
                if text and text != ' ':
                    icons.append(f"click({text}, {bounds_text})")
                    html2action[f"click({text}, {bounds_text})"] = line
                    continue

            alt_match = re.search(r'description="([^"]+)"', line)
            if alt_match:
                alt = alt_match.group(1).strip()
                if alt and alt != ' ':
                    icons.append(f"click({alt}, {bounds_text})")
                    html2action[f"click({alt}, {bounds_text})"] = line
                    continue

        # 处理可滚动元素
        if 'scrollable="true"' in line:
            bounds_match = re.search(r'bounds="(\[[0-9]+,[0-9]+\]\[[0-9]+,[0-9]+\])"', line)
            if bounds_match:  # 确保找到匹配项
                bounds_text = bounds_match.group(1).strip()
                scroll_actions = [
                    f"scroll({bounds_text},up)",
                    f"scroll({bounds_text},down)",
                    f"scroll({bounds_text},left)",
                    f"scroll({bounds_text},right)"
                ]
                bounds.extend(scroll_actions)
                for action in scroll_actions:
                    html2action[action] = bounds_text

    # 生成action space
    return icons, inputs, bounds, html2action


def process_user_input(user_input, elements_map, image):  # 处理编号映射关系。
    # Splitting the input for action and parameters
    parts = user_input.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    params = parts[1].rstrip(')').split(',') if len(parts) > 1 else []  # Parameters in the parentheses

    # Defining the action command and parameters
    action_command = ''
    params_command = ''

    # Determine the action and construct corresponding command
    if action == 'click':
        action_command = 'click'
        if params and params[0].isdigit() and int(params[0]) in elements_map:
            params_command = elements_map[int(params[0])]
    elif action == 'press':
        action_command = 'press'
        if params and params[0].isdigit() and int(params[0]) in elements_map:
            params_command = elements_map[int(params[0])]
    elif action == 'zoom':
        action_command = 'zoom'
        if params and params[0].isdigit() and int(params[0]) in elements_map:
            params_command = elements_map[int(params[0])]
    elif action == 'pinch':
        action_command = 'pinch'
        if params and params[0].isdigit() and int(params[0]) in elements_map:
            params_command = elements_map[int(params[0])]
    elif action == 'scroll':
        action_command = 'scroll'
        # Defining scroll directions as start and end coordinates
        if params and params[0].isdigit() and int(params[0]) in elements_map:
            html_element = elements_map[int(params[0])]
            direction = str(params[1])
            if len(params) > 2:
                scroll_type = 'long'
            else:
                scroll_type = 'short'
            params_command = calculate_scroll_parameters(html_element, direction, image, scroll_type)
            # print(params_command)
    elif action == 'input':
        action_command = 'input'
        if params and params[0].isdigit() and int(params[0]) in elements_map:
            params_command = elements_map[int(params[0])]
            if len(params) > 1:
                params_command += f", '{params[1]}'"

    # Construct the final command
    final_command = f"{action_command}({params_command})"

    return final_command


def process_action(answer, scroll, html2action):  # 将实际复杂指令转化为模型输出的简化指令格式
    parts = answer.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    params = parts[1].rstrip(')').split(',') if len(parts) > 1 else []
    if action == 'click':
        action_command = 'click'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        if text_match:
            # text = text_match.group(1).strip()
            # params_command = text
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    return f"{key}"

        alt_match = re.search(r'description="([^"]+)"', answer)
        if alt_match:
            # alt = alt_match.group(1).strip()
            # params_command = alt
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    return f"{key}"
        return "click error"
    elif action == 'scroll':
        action_command = 'scroll'
        match = re.search(r'\[([0-9]+, [0-9]+)\], \[([0-9]+, [0-9]+)\]', answer)
        bounds = [match.group(1), match.group(2)]
        # 解析bounds字符串"[x1,y1][x2,y2]"
        x1, y1 = map(int, bounds[0].split(','))
        x2, y2 = map(int, bounds[1].split(','))
        # Defining scroll directions as start and end coordinates
        for item in scroll:
            match = re.search(r'scroll\(\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\],(\w+)\)', item)
            if match:
                bound = f'[{match.group(1)}][{match.group(2)}]'
                direction = match.group(3)
                params_command = calculate_scroll_parameters(bound, direction)
                # print(f"([{x1}, {y1}), [{x2}, {y2}])")
                # print(params_command)
                coords = params_command
                formatted_coords = f"([{coords[0][0]}, {coords[0][1]}), [{coords[1][0]}, {coords[1][1]}])"
                # print(formatted_coords)
                if f"([{x1}, {y1}), [{x2}, {y2}])" == formatted_coords:
                    return item
        return "scroll error"

    elif action == 'input':
        action_command = 'input'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        if text_match:
            text = text_match.group(1)
            if text != ' ':
                for key, value in html2action.items():
                    if value == params[0]:
                        return f"{action_command}({key}, {params[1]})"
            else:
                for key, value in html2action.items():
                    if value == params[0]:
                        return f"{action_command}({key}, {params[1]})"
                return "input error"
        else:
            return "input error"


def map_and_reverse_complete_interactive_elements(html_content):  # 建立元素和数值的映射关系；
    lines = html_content.split('\n')
    interactive_elements = {}
    counter = 1  # Start numbering from 1

    for line in lines:
        # Check if the line contains a clickable, scrollable or input element
        if 'clickable="true"' in line or 'scrollable="true"' in line or 'input' in line:
            # Map the entire line (HTML tag) to the number
            interactive_elements[counter] = line.strip()
            # print(line.strip())
            counter += 1  # Increment the counter for the next interactive element

    return interactive_elements


def gen_action_list(action_space, mapping, current_text_list, image):
    action_tobe = []
    for index in action_space:
        category_name = action_space[index]

        action_list = []
        if category_name == "Clickables":
            action_res = "click(" + str(index) + ")"
            action_list.append(action_res)

        elif category_name == "Scrollables":
            action_res = "scroll(" + str(index) + ",up)"
            action_list.append(action_res)
            # action_res="scroll("+str(index)+",up, long)"
            # action_list.append(action_res)
            action_res = "scroll(" + str(index) + ",down)"
            action_list.append(action_res)
            # action_res="scroll("+str(index)+",down, long)"
            # action_list.append(action_res)
            action_res = "scroll(" + str(index) + ",left)"
            action_list.append(action_res)
            # action_res="scroll("+str(index)+",left, long)"
            # action_list.append(action_res)
            action_res = "scroll(" + str(index) + ",right)"
            action_list.append(action_res)
            # action_res="scroll("+str(index)+",right, long)"
            # action_list.append(action_res)
        elif category_name == "Inputs":
            action_res = "click(" + str(index) + ")"
            action_list.append(action_res)
            # random.shuffle(current_text_list)
            for temp_text in current_text_list:
                action_res = "input(" + str(index) + "," + temp_text + ")"
                if action_res not in action_list:
                    action_list.append(action_res)

        # window_size = driver.get_window_size()
        for action_res in action_list:
            action_res = process_user_input(action_res, mapping, image)
            if action_res not in action_tobe:
                action_tobe.append(action_res)
    return action_tobe


def save_json(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
        f.write('\n')
        f.close()


def dict_scroll_parameters(bounds, direction, image):  # 用于动作转换
    # print(bounds)
    match = re.search(r'\[([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?)\]', bounds)
    if match:
        x1, y1, x2, y2 = match.group(1), match.group(2), match.group(3), match.group(4)
        bounds = [match.group(1), match.group(2), match.group(3), match.group(4)]
    # 将坐标转换为浮点数
    x1, y1 = map(float, bounds[0:2])  # 第一个坐标对 [x1, y1]
    x2, y2 = map(float, bounds[2:4])
    # width, height = image.size
    # x1 = round(x1 / width, 3)
    # y1 = round(y1 / height, 3)
    # x2 = round(x2 / width, 3)
    # y2 = round(y2 / height, 3)

    # 计算中点坐标
    mid_x = round((x1 + x2) / 2, 3)
    mid_y = round((y1 + y2) / 2, 3)

    # 定义滚动偏移量
    offset_x = round((x2 - x1) / 4, 3)
    offset_y = round((y2 - y1) / 4, 3)

    # 根据方向计算滚动起始和结束坐标
    scroll_directions = {
        'up': ([int(mid_x), int(mid_y + offset_y)], [int(mid_x), int(mid_y - offset_y)]),
        'down': ([int(mid_x), int(mid_y - offset_y)], [int(mid_x), int(mid_y + offset_y)]),
        'left': ([int(mid_x + offset_x), int(mid_y)], [int(mid_x - offset_x), int(mid_y)]),
        'right': ([int(mid_x - offset_x), int(mid_y)], [int(mid_x + offset_x), int(mid_y)])
        }

    return scroll_directions[direction]


def dict_scroll_parameters_1(bounds, direction, image):  # 用于动作转换
    # print(bounds)
    match = re.search(r'\[([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?)\]', bounds)
    if match:
        x1, y1, x2, y2 = match.group(1), match.group(2), match.group(3), match.group(4)
        bounds = [match.group(1), match.group(2), match.group(3), match.group(4)]
    # 将坐标转换为浮点数
    x1, y1 = map(float, bounds[0:2])  # 第一个坐标对 [x1, y1]
    x2, y2 = map(float, bounds[2:4])
    x1, x2 = x1 * 720, x2 * 720
    y1, y2 = y1 * 1280, y2 * 1280
    # width, height = image.size
    # x1 = round(x1 / width, 3)
    # y1 = round(y1 / height, 3)
    # x2 = round(x2 / width, 3)
    # y2 = round(y2 / height, 3)

    # 计算中点坐标
    mid_x = round((x1 + x2) / 2, 3)
    mid_y = round((y1 + y2) / 2, 3)

    # 定义滚动偏移量
    offset_x = round((x2 - x1) / 4, 3)
    offset_y = round((y2 - y1) / 4, 3)

    # 根据方向计算滚动起始和结束坐标
    scroll_directions = {
        'up': ([mid_x, mid_y + offset_y], [mid_x, mid_y - offset_y]),
        'down': ([mid_x, mid_y - offset_y], [mid_x, mid_y + offset_y]),
        'left': ([mid_x + offset_x, mid_y], [mid_x - offset_x, mid_y]),
        'right': ([mid_x - offset_x, mid_y], [mid_x + offset_x, mid_y])
    }

    return scroll_directions[direction]


def calculate_scroll_parameters(html, direction, image, scroll_type='short'):
    width, height = image.size
    safe_margin = 10   # 安全边界距离
    match = re.search(r'\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]', html)
    bounds = [match.group(1), match.group(2)]
    # 解析bounds字符串"[x1,y1][x2,y2]"
    x1, y1 = map(int, bounds[0].split(','))
    x2, y2 = map(int, bounds[1].split(','))

    # 计算中点坐标
    mid_x = (x1 + x2) // 2
    mid_y = (y1 + y2) // 2

    if scroll_type == 'short':
        # 定义滚动偏移量
        offset_x = (x2 - x1) // 4
        offset_y = (y2 - y1) // 4

        # 根据方向计算滚动起始和结束坐标
        scroll_coordinates = {
            'up': ([mid_x, mid_y + offset_y], [mid_x, mid_y - offset_y]),
            'down': ([mid_x, mid_y - offset_y], [mid_x, mid_y + offset_y]),
            'left': ([mid_x + offset_x, mid_y], [mid_x - offset_x, mid_y]),
            'right': ([mid_x - offset_x, mid_y], [mid_x + offset_x, mid_y])
        }
        # print(scroll_coordinates)
    elif scroll_type == 'long':
        # 长距离滚动
        if direction == 'up':
            start_x = end_x = mid_x
            start_y = y2 - safe_margin
            end_y = safe_margin
        elif direction == 'down':
            start_x = end_x = mid_x
            start_y = y1 + safe_margin
            end_y = height - safe_margin
        elif direction == 'left':
            start_y = end_y = mid_y
            start_x = x2 - safe_margin
            end_x = safe_margin
        elif direction == 'right':
            start_y = end_y = mid_y
            start_x = x1 + safe_margin
            end_x = width - safe_margin
        else:
            return None  # 无效方向
        scroll_coordinates = {
            direction: ([start_x, start_y], [end_x, end_y])
        }
    else:
        return None  # 无效的滚动类型

    return scroll_coordinates[direction]


def calculate_scroll_parameters_backup(html, direction, image, scroll_type='short'):
    width, height = image.size
    safe_margin = 10   # 安全边界距离
    match = re.search(r'bounds="\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]"', html)
    bounds = [match.group(1), match.group(2)]
    # 解析bounds字符串"[x1,y1][x2,y2]"
    x1, y1 = map(int, bounds[0].split(','))
    x2, y2 = map(int, bounds[1].split(','))
    # print(x1,y1,x2,y2)
    width, height = image.size
    # print(width,height)
    x1 = round(x1 / width, 3)
    y1 = round(y1 / height, 3)
    x2 = round(x2 / width, 3)
    y2 = round(y2 / height, 3)

    # 计算中点坐标
    mid_x = round((x1 + x2) / 2, 3)
    mid_y = round((y1 + y2) / 2, 3)

    if scroll_type == 'short':
        # print(1)
        # 短距离滚动
        offset_x = round((x2 - x1) / 4, 3)
        offset_y = round((y2 - y1) / 4, 3)
        scroll_coordinates = {
            'up': ([mid_x, mid_y + offset_y], [mid_x, mid_y - offset_y]),
            'down': ([mid_x, mid_y - offset_y], [mid_x, mid_y + offset_y]),
            'left': ([mid_x + offset_x, mid_y], [mid_x - offset_x, mid_y]),
            'right': ([mid_x - offset_x, mid_y], [mid_x + offset_x, mid_y])
        }
        # print(scroll_coordinates)
    elif scroll_type == 'long':
        # 长距离滚动
        if direction == 'up':
            start_x = end_x = mid_x
            start_y = y2 - safe_margin
            end_y = safe_margin
        elif direction == 'down':
            start_x = end_x = mid_x
            start_y = y1 + safe_margin
            end_y = height - safe_margin
        elif direction == 'left':
            start_y = end_y = mid_y
            start_x = x2 - safe_margin
            end_x = safe_margin
        elif direction == 'right':
            start_y = end_y = mid_y
            start_x = x1 + safe_margin
            end_x = width - safe_margin
        else:
            return None  # 无效方向
        scroll_coordinates = {
            direction: ([start_x, start_y], [end_x, end_y])
        }
    else:
        return None  # 无效的滚动类型

    return scroll_coordinates[direction]


def display_html_and_mapping(html_content, elements_map):
    # Outputting the entire HTML content
    # print("[HTML Content]:")
    # print(html_content)
    # print("[Interactive Elements Mapping]:")
    # Initialize categories
    clickables = {}
    scrollables = {}
    inputs = {}  # Assuming we could identify input elements somehow

    # Iterating through the elements map to categorize
    for index, html in elements_map.items():
        if 'input' in html:
            inputs[index] = html
        elif 'EditText' in html:
            inputs[index] = html
        elif 'scrollable="true"' in html:
            scrollables[index] = html
        elif 'clickable="true"' in html:
            clickables[index] = html

    # Outputting categorized elements
    categories = [("Clickables", clickables), ("Scrollables", scrollables), ("Inputs", inputs)]
    action_space = {}
    for category_name, category_map in categories:
        if category_map:  # Only print if category has items
            # print(f"[{category_name}]:")
            max_index_length = len(str(max(category_map.keys()))) if category_map else 0
            for index, html in category_map.items():
                description = ""
                # Extracting a brief description
                if 'description="' in html:
                    description = html.split('description="')[1].split('"')[0]
                elif 'class="' in html:
                    class_name = html.split('class="')[1].split('"')[0]
                    # Check if there is visible text inside the element
                    inner_text = html.split('>')[1].split('<')[0] if '>' in html and '<' in html else ""
                    if not inner_text.strip():
                        description = f"Empty {class_name}"
                    else:
                        description = inner_text.strip()

                # Adding bounds if the element is scrollable
                if 'scrollable="true"' in html and 'bounds="' in html:
                    bounds = html.split('bounds="')[1].split('"')[0]
                    description += f" ({bounds})" if bounds else ""

                if description:  # Only print if there's a description or text content
                    # print(f"{index:{max_index_length}}: {description}")

                    action_space[index] = category_name
    return action_space


def is_image_valid(image_file_path):
    try:
        with Image.open(image_file_path) as img:
            img.verify()  # Verify that the image is intact
        return True
    except (IOError, SyntaxError) as e:
        print(f"Image file {image_file_path} is not valid: {e}")
        return False


def is_file_empty(file_path):
    return os.path.exists(file_path) and os.path.getsize(file_path) > 0


def load_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        return data


def check_ref_content(input_string):
    # 使用正则表达式匹配 <ref> 和 </ref> 之间的内容
    match = re.search(r'<ref>(.*?)</ref>', input_string)

    if match:
        content = match.group(1).strip()  # 获取 <ref> 和 </ref> 之间的内容并去除前后空格
        if content:  # 如果内容不为空
            return content
        else:
            return None
    return None


def generate_four_action_space(xml_content, current_text_list, image):
    # 四个输出分别是 长元素，长动作，短元素，短动作
    anytree_root = parse_xml_to_anytree(xml_content)
    # html_code is the long element list
    html_code = any_tree_to_html(anytree_root, 0, None)
    mapping = map_and_reverse_complete_interactive_elements(html_code)
    action_space = display_html_and_mapping(html_code, mapping)
    # action_list is the long action list
    long_action_list = gen_action_list(action_space, mapping, current_text_list, image)
    icons, inputs, bounds, html2action = box_actions_generate_normal(html_code, xml_content, current_text_list, image)
    # print(bounds)
    # print(html2action)
    short_action_list = icons + inputs + bounds
    long_element_list = list(html_code.split('\n'))
    # print(long_element_list)
    # print("*************")
    # print(long_action_list)
    # print("*************")
    # print(short_action_list)
    # print(icons, inputs, bounds)
    # print("*************")
    short_element_list = list(html2action.keys())
    # print(short_element_list)
    return long_element_list, long_action_list, short_element_list, short_action_list


def get_long_action_backup(user_input, xml_content, image):  # 将模型输入转化为实际的执行指令
    anytree_root = parse_xml_to_anytree(xml_content)
    # html_code is the long element list
    html_code = any_tree_to_html_box(anytree_root, 0, None)
    elements_map = map_and_reverse_complete_interactive_elements(html_code)
    icons, inputs, scroll, html2action = box_actions_generate(html_code, xml_content, current_text_list, image)
    # print(html2action)
    # print(elements_map)
    # Splitting the input for action and parameters
    parts = user_input.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    # Defining the action command and parameters
    action_command = ''
    params_command = ''
    # Determine the action and construct corresponding command
    if action == 'click':
        action_command = 'click'
        match = re.search(r'click\((.*?)\)', user_input)
        if match:
            text = match.group(1)
            for key, value in html2action.items():
                if text in key:
                    return f"{action_command}({value})"

            return final_command
        else:
            return "click:模型输入转化为实际输入失败"
    elif action == 'scroll':
        action_command = 'scroll'
        # Defining scroll directions as start and end coordinates
        match = re.search(r'scroll\(\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\],(\w+)\)', item)
        if match:
            bound = f'[{match.group(1)}][{match.group(2)}]'
            direction = match.group(3)
            params_command = dict_scroll_parameters(bounds, direction, image)
            final_command = f"{action_command}{params_command}"
            return final_command
        else:
            return "scroll:模型输入转化为实际输入失败"
    elif action == 'input':
        action_command = 'input'
        params = parts[1].rstrip(')').split(', ') if len(parts) > 1 else []  # Parameters in the parentheses
        match = re.search(r'(?<=</box>, ).*?(?=\))', user_input)
        for key, value in html2action.items():
            if params and params[0] in key:
                if match:
                    text = match.group(0)
                    params_command += f"{value}" + "," + f"{text}"
                    return f"{action_command}({params_command})"

    # Construct the final command
    final_command = f"{action_command}({params_command})"

    return final_command


def get_long_action(user_input, xml_content, image, current_text_list):  # 将模型输入转化为实际的执行指令
    anytree_root = parse_xml_to_anytree(xml_content)
    # html_code is the long element list
    html_code = any_tree_to_html_box(anytree_root, 0, None)
    elements_map = map_and_reverse_complete_interactive_elements(html_code)
    icons, inputs, scroll, html2action = box_actions_generate_normal(html_code, xml_content, current_text_list, image)
    # print(html2action)
    # print(elements_map)
    # Splitting the input for action and parameters
    parts = user_input.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    # Defining the action command and parameters
    action_command = ''
    params_command = ''
    # Determine the action and construct corresponding command
    if action == 'click':
        action_command = 'click'
        match = re.search(r'click\((.*?)\)', user_input)
        if match:
            text = match.group(1)
            for key, value in html2action.items():
                if text in key:
                    return f"{action_command}({value})"
            final_command = f"{action_command}{params_command}"
            return "click:模型输入转化为实际输入失败"
        else:
            return "click:模型输入转化为实际输入失败"
    elif action == 'scroll':
        action_command = 'scroll'
        # Defining scroll directions as start and end coordinates
        match = re.search(r'scroll\(<box>\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]</box>,(\w+)\)', user_input)
        if match:
            bounds = f'[{match.group(1)}, {match.group(2)}, {match.group(3)}, {match.group(4)}]'
            direction = match.group(5)
            params_command = dict_scroll_parameters_1(bounds, direction, image)
            final_command = f"{action_command}{params_command}"
            return "scroll:模型输入转化为实际输入失败"
        else:
            return "scroll:模型输入转化为实际输入失败"
    elif action == 'input':
        action_command = 'input'
        params = parts[1].rstrip(')').split(', ') if len(parts) > 1 else []  # Parameters in the parentheses
        match = re.search(r'(?<=</box>, ).*?(?=\))', user_input)
        for key, value in html2action.items():
            if params and params[0] in key:
                if match:
                    text = match.group(0)
                    params_command += f"{value}" + "," + f"{text}"
                    return f"{action_command}({params_command})"

    # Construct the final command
    final_command = f"{action_command}({params_command})"

    return final_command


def dict_scroll_parameters_1(bounds, direction, image):  # 用于动作转换
    # print(bounds)
    match = re.search(r'\[([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?), ([0-9]+(?:\.[0-9]+)?)\]', bounds)
    if match:
        x1, y1, x2, y2 = match.group(1), match.group(2), match.group(3), match.group(4)
        bounds = [match.group(1), match.group(2), match.group(3), match.group(4)]
    # 将坐标转换为浮点数
    x1, y1 = map(float, bounds[0:2])  # 第一个坐标对 [x1, y1]
    x2, y2 = map(float, bounds[2:4])
    x1, x2 = x1 * 720, x2 * 720
    y1, y2 = y1 * 1280, y2 * 1280
    # width, height = image.size
    # x1 = round(x1 / width, 3)
    # y1 = round(y1 / height, 3)
    # x2 = round(x2 / width, 3)
    # y2 = round(y2 / height, 3)

    # 计算中点坐标
    mid_x = round((x1 + x2) / 2, 3)
    mid_y = round((y1 + y2) / 2, 3)

    # 定义滚动偏移量
    offset_x = round((x2 - x1) / 4, 3)
    offset_y = round((y2 - y1) / 4, 3)

    # 根据方向计算滚动起始和结束坐标
    scroll_directions = {
        'up': ([mid_x, mid_y + offset_y], [mid_x, mid_y - offset_y]),
        'down': ([mid_x, mid_y - offset_y], [mid_x, mid_y + offset_y]),
        'left': ([mid_x + offset_x, mid_y], [mid_x - offset_x, mid_y]),
        'right': ([mid_x - offset_x, mid_y], [mid_x + offset_x, mid_y])
    }

    return scroll_directions[direction]


def get_long_action_align(user_input, xml_content, image, current_text_list):  # 将模型输入转化为实际的执行指令
    anytree_root = parse_xml_to_anytree(xml_content)
    # html_code is the long element list
    html_code = any_tree_to_html_box(anytree_root, 0, None)
    elements_map = map_and_reverse_complete_interactive_elements(html_code)
    icons, inputs, scroll, html2action = box_actions_generate_normal(html_code, xml_content, current_text_list, image)
    # print(html2action)
    # print(elements_map)
    # Splitting the input for action and parameters
    parts = user_input.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    # Defining the action command and parameters
    action_command = ''
    params_command = ''
    # Determine the action and construct corresponding command
    if action == 'click':
        action_command = 'click'
        match = re.search(r'click\((.*?)\)', user_input)
        if match:
            text = match.group(1)
            for key, value in html2action.items():
                if text in key:
                    return f"{action_command}({value})"
            # print("here")
            if "<ref>" in user_input and "</ref>" in user_input:
                refName = user_input.split("<ref>")[1].split("</ref>")[0]
                # print(refName)
                if len(refName) > 1:
                    for key, value in html2action.items():
                        if refName in key:
                            return f"{action_command}({value})"
            if "<box>" in user_input and "</box>" in user_input:
                box_text = user_input.split("<box>")[1].split("</box>")[0]
                if len(box_text) > 1:
                    for key, value in html2action.items():
                        if box_text in key:
                            return f"{action_command}({value})"
            final_command = f"{action_command}{params_command}"
            return final_command
        else:
            return "click:模型输入转化为实际输入失败"
    elif action == 'scroll':
        action_command = 'scroll'
        # Defining scroll directions as start and end coordinates
        match = re.search(r'scroll\(<box>\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]</box>,(\w+)\)', user_input)
        if match:
            bounds = f'[{match.group(1)}, {match.group(2)}, {match.group(3)}, {match.group(4)}]'
            direction = match.group(5)
            params_command = dict_scroll_parameters_1(bounds, direction, image)
            final_command = f"{action_command}{params_command}"
            return final_command
        else:
            return "scroll:模型输入转化为实际输入失败"
    elif action == 'input':
        action_command = 'input'
        params = parts[1].rstrip(')').split(', ') if len(parts) > 1 else []  # Parameters in the parentheses
        match = re.search(r'(?<=</box>, ).*?(?=\))', user_input)
        for key, value in html2action.items():
            if params and params[0] in key:
                if match:
                    text = match.group(0)
                    params_command += f"{value}" + "," + f"{text}"
                    return f"{action_command}({params_command})"

    # Construct the final command
    final_command = f"{action_command}({params_command})"

    return final_command


def get_short_action_backup(answer, xml_content, current_text_list):  # 将实际指令转化为模型输入的格式
    anytree_root = parse_xml_to_anytree(xml_content)
    # html_code is the long element list
    html_code = any_tree_to_html(anytree_root, 0, None)
    icons, inputs, scroll, html2action = box_actions_generate_1(html_code, xml_content, current_text_list)
    # print(html2action)
    # print(scroll)
    parts = answer.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    params = parts[1].rstrip(')').split(',') if len(parts) > 1 else []
    if action == 'click':
        action_command = 'click'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        if text_match:
            # text = text_match.group(1).strip()
            # params_command = text
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    match = re.search(r'(?<=</box>, ).*?(?=\))', key)
                    # print(params_input)
                    if match:
                        continue
                    else:
                        return f"{action_command}({key})"

        alt_match = re.search(r'description="([^"]+)"', answer)
        if alt_match:
            # alt = alt_match.group(1).strip()
            # params_command = alt
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    match = re.search(r'(?<=</box>, ).*?(?=\))', key)
                    # print(params_input)
                    if match:
                        continue
                    else:
                        return f"{action_command}({key})"
        else:
            for key, value in html2action.items():
                if value == params[0]:
                    return f"{action_command}({key})"
        return "click error"
    elif action == 'scroll':
        action_command = 'scroll'
        match = re.search(r'\[([0-9]+, [0-9]+)\], \[([0-9]+, [0-9]+)\]', answer)
        bounds = [match.group(1), match.group(2)]
        # 解析bounds字符串"[x1,y1][x2,y2]"
        x1, y1 = map(int, bounds[0].split(','))
        x2, y2 = map(int, bounds[1].split(','))
        # Defining scroll directions as start and end coordinates
        for item in scroll:
            match = re.search(r'scroll\(<box>\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]</box>,(\w+)\)', item)
            if match:
                bound = f'[{match.group(1)}][{match.group(2)}]'
                direction = match.group(3)
                params_command = dict_scroll_parameters(bound, direction)
                # print(f"([{x1}, {y1}), [{x2}, {y2}])")
                # print(params_command)
                coords = params_command
                formatted_coords = f"([{coords[0][0]}, {coords[0][1]}), [{coords[1][0]}, {coords[1][1]}])"
                # print(formatted_coords)
                if f"([{x1}, {y1}), [{x2}, {y2}])" == formatted_coords:
                    return item
        return "scroll error"

    elif action == 'input':
        action_command = 'input'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        # print(params[1].replace("'", "").strip())
        if text_match:
            text = text_match.group(1)
            if text != ' ':
                for key, value in html2action.items():
                    if value == params[0] and params[1].replace("'", "").strip() in key:
                        return f"{action_command}{key}"
            else:
                for key, value in html2action.items():
                    if value == params[0] and params[1].replace("'", "").strip() in key:
                        return f"{action_command}{key}"
                return "input error"
        else:
            return "input error"


def get_short_action(answer, xml_content, current_text_list, image):  # 将实际指令转化为模型输入的格式
    anytree_root = parse_xml_to_anytree(xml_content)
    # html_code is the long element list
    html_code = any_tree_to_html(anytree_root, 0, None)
    icons, inputs, scroll, html2action = box_actions_generate_normal_1(html_code, xml_content, current_text_list, image)
    # print(html2action)
    # print(icons)
    # print(inputs)
    # print(scroll)
    parts = answer.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    params = parts[1].rstrip(')').split(',') if len(parts) > 1 else []
    if action == 'click':
        action_command = 'click'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        if text_match:
            # text = text_match.group(1).strip()
            # params_command = text
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    match = re.search(r'(?<=</box>, ).*?(?=\))', key)
                    # print(params_input)
                    if match:
                        continue
                    else:
                        return f"{action_command}({key})"

        alt_match = re.search(r'description="([^"]+)"', answer)
        if alt_match:
            # alt = alt_match.group(1).strip()
            # params_command = alt
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    match = re.search(r'(?<=</box>, ).*?(?=\))', key)
                    # print(params_input)
                    if match:
                        continue
                    else:
                        return f"{action_command}({key})"
        else:
            for key, value in html2action.items():
                if value == params[0]:
                    return f"{action_command}({key})"
        return "click error"
    elif action == 'scroll':
        action_command = 'scroll'
        match = re.search(r'\[([0-9]+, [0-9]+)\], \[([0-9]+, [0-9]+)\]', answer)
        # match = re.search(r'\[([0-9]+(?:\.[0-9]+)?),\s*([0-9]+(?:\.[0-9]+)?)\],\s*\[([0-9]+(?:\.[0-9]+)?),\s*([0-9]+(?:\.[0-9]+)?)\]', answer)
        # bounds = [match.group(1), match.group(2), match.group(3), match.group(4)]
        # # 将坐标转换为浮点数
        # x1, y1 = map(float, bounds[0:2])  # 第一个坐标对 [x1, y1]
        # x2, y2 = map(float, bounds[2:4])
        # match = re.search(r'\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]', answer)
        bounds = [match.group(1), match.group(2)]
        # 解析bounds字符串"[x1,y1][x2,y2]"
        x1, y1 = map(int, bounds[0].split(','))
        x2, y2 = map(int, bounds[1].split(','))
        # Defining scroll directions as start and end coordinates
        for item in scroll:
            match = re.search(r'scroll\(<box>\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]</box>,(\w+)\)', item)
            if match:
                # bound = f'[{match.group(1)},{match.group(2)},{match.group(3)},{match.group(4)}]'
                search = f'<box>[{match.group(1)},{match.group(2)}][{match.group(3)},{match.group(4)}]</box>'
                bound = html2action[search]
                # [{normalized_x:.3f},{normalized_y:.3f}]
                direction = match.group(5)
                params_command = calculate_scroll_parameters(bound, direction, image)
                # print(f"([{x1}, {y1}), [{x2}, {y2}])")
                # print(params_command)
                coords = params_command
                formatted_coords = f"([{coords[0][0]}, {coords[0][1]}], [{coords[1][0]}, {coords[1][1]}])"
                # print(formatted_coords)
                if f"([{x1}, {y1}], [{x2}, {y2}])" == formatted_coords:
                    return item
        return "scroll error"

    elif action == 'input':
        action_command = 'input'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        # print(params[1].replace("'", "").strip())
        if text_match:
            text = text_match.group(1)
            if text != ' ':
                for key, value in html2action.items():
                    if value == params[0] and params[1].replace("'", "").strip() in key:
                        return f"{action_command}{key}"
            else:
                for key, value in html2action.items():
                    if value == params[0] and params[1].replace("'", "").strip() in key:
                        return f"{action_command}{key}"
                return "input error"
        else:
            return "input error"


def get_short_action_test(answer, xml_content, current_text_list, image):  # 将实际指令转化为模型输入的格式
    anytree_root = parse_xml_to_anytree(xml_content)
    # html_code is the long element list
    html_code = any_tree_to_html(anytree_root, 0, None)
    icons, inputs, scroll, html2action = box_actions_generate_normal_1(html_code, xml_content, current_text_list, image)
    # print(html2action)
    # print(icons)
    # print(inputs)
    # print(scroll)
    parts = answer.split('(', 1)
    action = parts[0].strip().lower()  # Action: click, scroll, input
    params = parts[1].rstrip(')').split(',') if len(parts) > 1 else []
    if action == 'click':
        action_command = 'click'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        if text_match:
            text = text_match.group(1).strip()
            # params_command = text
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    # if text == value:
                    match = re.search(r'(?<=</box>, ).*?(?=\))', key)
                    # print(params_input)
                    if match:
                        continue
                    else:
                        return f"{action_command}({key})"

        alt_match = re.search(r'description="([^"]+)"', answer)
        if alt_match:
            alt = alt_match.group(1).strip()
            # params_command = alt
            # return f"{action_command}({params_command})"
            for key, value in html2action.items():
                if value == params[0]:
                    # if alt == value:
                    match = re.search(r'(?<=</box>, ).*?(?=\))', key)
                    # print(params_input)
                    if match:
                        continue
                    else:
                        return f"{action_command}({key})"
        else:
            for key, value in html2action.items():
                if value == params[0]:
                    return f"{action_command}({key})"
        return "click error"
    elif action == 'scroll':
        action_command = 'scroll'
        match = re.search(r'\[([0-9]+, [0-9]+)\], \[([0-9]+, [0-9]+)\]', answer)
        # match = re.search(r'\[([0-9]+(?:\.[0-9]+)?),\s*([0-9]+(?:\.[0-9]+)?)\],\s*\[([0-9]+(?:\.[0-9]+)?),\s*([0-9]+(?:\.[0-9]+)?)\]', answer)
        # bounds = [match.group(1), match.group(2), match.group(3), match.group(4)]
        # # 将坐标转换为浮点数
        # x1, y1 = map(float, bounds[0:2])  # 第一个坐标对 [x1, y1]
        # x2, y2 = map(float, bounds[2:4])
        # match = re.search(r'\[([0-9]+,[0-9]+)\]\[([0-9]+,[0-9]+)\]', answer)
        bounds = [match.group(1), match.group(2)]
        # 解析bounds字符串"[x1,y1][x2,y2]"
        x1, y1 = map(int, bounds[0].split(','))
        x2, y2 = map(int, bounds[1].split(','))
        # Defining scroll directions as start and end coordinates
        for item in scroll:
            match = re.search(r'scroll\(<box>\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]\[([0-9]+(?:\.[0-9]+)?),([0-9]+(?:\.[0-9]+)?)\]</box>,(\w+)\)', item)
            if match:
                # bound = f'[{match.group(1)},{match.group(2)},{match.group(3)},{match.group(4)}]'
                search = f'<box>[{match.group(1)},{match.group(2)}][{match.group(3)},{match.group(4)}]</box>'
                bound = html2action[search]
                # [{normalized_x:.3f},{normalized_y:.3f}]
                direction = match.group(5)
                params_command = calculate_scroll_parameters(bound, direction, image)
                # print(f"([{x1}, {y1}), [{x2}, {y2}])")
                # print(params_command)
                coords = params_command
                formatted_coords = f"([{coords[0][0]}, {coords[0][1]}], [{coords[1][0]}, {coords[1][1]}])"
                # print(formatted_coords)
                if f"([{x1}, {y1}], [{x2}, {y2}])" == formatted_coords:
                    return item
        return "scroll error"

    elif action == 'input':
        action_command = 'input'
        text_match = re.search(r'>\s*([^<>]+)\s*<', answer)
        # print(params[1].replace("'", "").strip())
        if text_match:
            text = text_match.group(1)
            if text != ' ':
                for key, value in html2action.items():
                    if value == params[0] and params[1].replace("'", "").strip() in key:
                        return f"{action_command}{key}"
            else:
                for key, value in html2action.items():
                    if value == params[0] and params[1].replace("'", "").strip() in key:
                        return f"{action_command}{key}"
                return "input error"
        else:
            return "input error"


def load_dict(path):
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        data_dict = json.loads(data)
        return data_dict


if __name__ == '__main__':
    # data = load_dict('/home/corpus/arm_01/starbucks_graph_8200/all_page_id.json')
    # output_link = '/home/corpus/MobileGraph/train_0723/caption/rawTask/starbucks/filtered.txt'
    # filtered_data = {key: value for key, value in data.items() if "_275_" in key}
    # print(filtered_data)
    # data_list = []
    # for key, value in filtered_data.items():
    #     data_list.append(key)
    # with open(output_link, 'w', encoding='utf-8') as file:
    #     file.write("\n".join(data_list))
    # print(filtered_data)
    # app_parameters=load_json("/home/corpus/app_parameters.json")
    # root_dir = '/home/corpus/arm_01/starbucks_graph_8202'
    # print(filtered_data)
    app_parameters = load_json("/home/corpus/app_parameters.json")
    root_dir = '/home/corpus/arm_01/starbucks_graph_8202'
    folder_path = '/home/corpus/arm_01/ctrip_graph_8100/ctrip0_3_77_2272_2894'
    folder = 'ctrip0_3_77_2272'
    image_name = 'ctrip0_3_77_2272'
    # action1 = 'scroll(([360, 951], [11, 99]))'
    name_parts = folder.split('_')
    prefix = ''.join([c for c in name_parts[0] if c.isalpha()])  # 提取前缀（Qunar）
    for temp_json in app_parameters["data"]:
        if temp_json["name_en"] == prefix:
            current_text_list = temp_json["text"]
    # html_file_path = os.path.join(folder_path, f"{image_name}-html.txt")
    # xml_file_path = os.path.join(folder_path, f"{image_name}-xml.txt")
    xml_file_path = '/home/corpus/arm_01/check/0-xml.txt'
    image_file_path = os.path.join(folder_path, f"{image_name}-screen.png")
    with open(xml_file_path, 'r', encoding='utf-8') as file:
        xml_content = file.read()
    with open(image_file_path, 'rb') as file:
        image = Image.open(file)
        # height, width = image.size
    # print(xml_content)
    long_element_list, long_action_list, short_element_list, short_action_list = generate_four_action_space(xml_content, current_text_list, image)
    # print(long_element_list)
    # print(action_res = normalize_scroll_bounds(action_res, image))

    print(long_action_list)
    print("*************")
    print(short_action_list)
    # print("*************")
    # long_action = random.choice(long_action_list)
    # short = get_short_action_test(long_action, xml_content, current_text_list, image)
    # print("*************")
    # print(long_action)
    # print(short)
    # short_action = random.choice(short_action_list)
    # long = get_long_action(short_action, xml_content, image, current_text_list)
    # print(short_action)
    # print(long)
    # print(icons, inputs, bounds)
    # print("*************")
    # print(short_element_list)

    # # build_action_space
    # for folder in tqdm(os.listdir(root_dir), desc="Processing folders"):
    #     folder_path = os.path.join(root_dir, folder)
    #     if os.path.isdir(folder_path):
    #         name_parts = folder.split('_')
    #         prefix = ''.join([c for c in name_parts[0] if c.isalpha()])  # 提取前缀（Qunar）
    #         for temp_json in app_parameters["data"]:
    #             if temp_json["name_en"]==prefix:
    #                 current_text_list=temp_json["text"]
    #         name_list = ['_'.join(name_parts[:i+1]) for i in range(len(name_parts))]
    #         for i in range(len(name_list) - 1):
    #             image_name = name_list[i]
    #             next_image_name = name_list[i + 1]
    #             html_file_path = os.path.join(folder_path, f"{image_name}-html.txt")
    #             xml_file_path = os.path.join(folder_path, f"{image_name}-xml.txt")
    #             json_file_path = os.path.join(folder_path, f"{next_image_name}.json")
    #             image_file_path = os.path.join(folder_path, f"{image_name}-screen.png")
    #             if is_file_empty(xml_file_path) and is_file_empty(json_file_path) and is_image_valid(image_file_path):
    #                 # 读取HTML文件内容
    #                 with open(xml_file_path, 'r', encoding='utf-8') as file:
    #                     xml_content = file.read()
    #                 with open(json_file_path, 'r', encoding='utf-8') as f:  # action_json
    #                     json_content = json.load(f)
    #                 # print(json_content['history_actions'])
    #                 anytree_root = parse_xml_to_anytree(xml_content)
    #                 # translate xml to html
    #                 html_code = any_tree_to_html(anytree_root, 0, None)
    #                 # print(html_code)
    #                 mapping = map_and_reverse_complete_interactive_elements(html_code)
    #                 # print(mapping)
    #                 action_space = display_html_and_mapping(html_code, mapping)
    #                 # print(action_space)
    #                 action_list= gen_action_list(action_space, mapping, current_text_list)
    #                 # print("action space:", action_list)
    #                 action_origin = json_content['history_actions'][-1]
    #                 # print("record action: ", action_origin)
    #                 data_json = {"action_space": action_list}
    #                 # icons, inputs, bounds, html2action = box_actions_generate(html_code, xml_content)
    #                 # output = process_action(action_origin, bounds, html2action)
    #                 # print("action: ", output)
    #                 #
    #                 # print("action space:", action_list)
    #                 if action_origin in action_list:
    #                     # 保存描述到文件
    #                     print("action in space!")
    #                     actionspace_file = os.path.join(folder_path, f"{image_name}-actionspace.json")
    #                     # with open(actionspace_file, 'w', encoding='utf-8') as file:
    #                     #     file.write(action_list)
    #                     save_json(actionspace_file, data_json)
    #                 else:
    #                     print("action not in space!")
    #                     action_list_before = 'wrong'
    #                     actionspace_file = os.path.join(folder_path, f"{image_name}-actionwrong.json")
    #                     # with open(description_file, 'w', encoding='utf-8') as file:
    #                     #     file.write(action_list_before)
    #                     save_json(actionspace_file, data_json)
    #             else:
    #                 action_list_before = 'wrong'
    #                 actionspace_file = os.path.join(folder_path, f"{image_name}-xmlorpngwrong.json")
    #                 # with open(description_file, 'w', encoding='utf-8') as file:
    #                 #     file.write(action_list_before)
    #                 save_json(actionspace_file, {})
    #         image_name = name_list[-1]
    #         xml_file_path = os.path.join(folder_path, f"{image_name}-xml.txt")
    #         with open(xml_file_path, 'r', encoding='utf-8') as file:
    #             xml_content = file.read()
    #         anytree_root = parse_xml_to_anytree(xml_content)
    #         # translate xml to html
    #         html_code = any_tree_to_html(anytree_root, 0, None)
    #         # print(html_code)
    #         mapping = map_and_reverse_complete_interactive_elements(html_code)
    #         # print(mapping)
    #         action_space = display_html_and_mapping(html_code, mapping)
    #         # print(action_space)
    #         action_list= gen_action_list(action_space, mapping, current_text_list)
    #         data_json = {"action_space": action_list}
    #         actionspace_file = os.path.join(folder_path, f"{image_name}-actionspace.json")
    #         save_json(actionspace_file, data_json)
