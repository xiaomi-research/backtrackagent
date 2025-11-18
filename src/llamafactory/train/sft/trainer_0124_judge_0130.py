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
from transformers import Qwen2VLForConditionalGeneration
import numpy as np
import torch
from torch import nn
from transformers import Seq2SeqTrainer, AutoProcessor
from typing_extensions import override
from qwen_vl_utils import process_vision_info

from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ..callbacks import PissaConvertCallback, SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


from transformers.utils import is_sagemaker_mp_enabled, is_peft_available
from transformers.integrations.deepspeed import deepspeed_init, deepspeed_load_checkpoint, is_deepspeed_available


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments
# import xml.etree.ElementTree as ET
import defusedxml.ElementTree as ET
from anytree import Node
from tqdm import tqdm
import random

import re
from PIL import Image

# from .action_space_check import *
logger = get_logger(__name__)


if is_peft_available():
    from peft import PeftModel


def _is_peft_model(model):
    if is_peft_available():
        classes_to_check = (PeftModel,) if is_peft_available() else ()
        # Here we also check if the model is an instance of `PeftMixedModel` introduced in peft>=0.7.0: https://github.com/huggingface/transformers/pull/28321
        if version.parse(importlib.metadata.version("peft")) >= version.parse("0.7.0"):
            from peft import PeftMixedModel

            classes_to_check = (*classes_to_check, PeftMixedModel)
        return isinstance(model, classes_to_check)
    return False


class CustomSeq2SeqTrainerJudge(Seq2SeqTrainer):
    r"""
    Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE.
    """

    def __init__(
        self, judge_model, finetuning_args: "FinetuningArguments", processor: Optional["ProcessorMixin"], **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))
        torch.manual_seed(1234)
        self.processor = AutoProcessor.from_pretrained("/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1217_ActionSpace_e3/checkpoint-6087/")

        # self.judge_model = Qwen2VLForConditionalGeneration.from_pretrained("/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0106_1224_judge_all_e5/checkpoint-45980", torch_dtype="auto", device_map="auto")#
        # self.judge_model = self.accelerator.prepare(judge_model)

        # self.judge_model_wrapped=judge_model
        self.judge_model = self.accelerator._prepare_deepspeed(judge_model)

        '''
        judge_model = self._wrap_model(self.judge_model_wrapped)

        # as the model is wrapped, don't use `accelerator.prepare`
        # this is for unhandled cases such as
        # FSDP-XLA, SageMaker MP/DP, DataParallel, IPEX
        use_accelerator_prepare = True if judge_model is self.judge_model else False

        delay_optimizer_creation =self.is_fsdp_xla_enabled or self.is_fsdp_enabled or  is_sagemaker_mp_enabled()

        if delay_optimizer_creation:
            if use_accelerator_prepare:
                self._fsdp_qlora_plugin_updates()
                self.judge_model = self.accelerator.prepare(self.judge_model)
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        # prepare using `accelerator` prepare
        if use_accelerator_prepare:
            self.judge_model.train()
            if hasattr(self.lr_scheduler, "step"):
                if self.use_apex:
                    judge_model = self.accelerator.prepare(self.judge_model)
                else:
                    judge_model, self.judge_optimizer = self.accelerator.prepare(self.judge_model, self.optimizer)
            else:
                # to handle cases wherein we pass "DummyScheduler" such as when it is specified in DeepSpeed config.
                judge_model, self.judge_optimizer, self.judge_lr_scheduler = self.accelerator.prepare(
                    self.judge_model, self.optimizer, self.lr_scheduler
                )
        elif self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            # In this case we are in DDP + LOMO, which should be supported
            self.judge_optimizer = self.accelerator.prepare(self.optimizer)

        if self.is_fsdp_enabled:
            self.judge_model = self.judge_model_wrapped = judge_model

        # for the rest of this function `model` is the outside model, whether it was wrapped or not
        if judge_model is not self.judge_model:
            self.judge_model_wrapped = judge_model

        # backward compatibility
        if self.is_deepspeed_enabled:
            self.judge_deepspeed = self.judge_model_wrapped

        # ckpt loading
        resume_from_checkpoint="/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_ActionSpace_size2408_minlei_e2/checkpoint-8116"
        #resume_from_checkpoint="/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0106_1224_judge_all_e5/checkpoint-45980"
        if resume_from_checkpoint is not None:
            #if self.is_deepspeed_enabled:
            #    deepspeed_load_checkpoint(
            #        self.judge_model_wrapped, resume_from_checkpoint, load_module_strict=False
            #    )
            #elif is_sagemaker_mp_enabled() or self.is_fsdp_enabled:
            self._load_from_checkpoint(resume_from_checkpoint, self.judge_model_wrapped)
        self.judge_model=self.judge_model_wrapped
        '''

        # self.judge_model  = self._wrap_model(judge_model)

        # self.judge_model = self.accelerator.prepare(self.judge_model)
        '''
        reward_model_args = ModelArguments.copyfrom(
            model_args,
            model_name_or_path=finetuning_args.reward_model,
            adapter_name_or_path=finetuning_args.reward_model_adapters,
            quantization_bit=finetuning_args.reward_model_quantization_bit,
        )
        reward_finetuning_args = FinetuningArguments()
        tokenizer = load_tokenizer(reward_model_args)["tokenizer"]
        reward_model = load_model(
            tokenizer, reward_model_args, reward_finetuning_args, is_trainable=False, add_valuehead=True
        )
        '''

        if finetuning_args.pissa_convert:
            self.add_callback(PissaConvertCallback)

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        self.app_parameters = self.load_json("/wqz/mnt/wuqinzhuo/Backtrack/test/app_parameters.json")
        self.app_parameters_dict = {}

        for temp_json in self.app_parameters["data"]:
            self.app_parameters_dict[temp_json["name_en"]] = [temp_json["adb"], temp_json["text"]]

        self.all_action_id_dict = {}
        dir_list = os.listdir("/mnt/c3-corpus/arm_01/")

        for dir_name in dir_list:
            name_en = dir_name.split("_")[0]
            data_output_path = "/mnt/c3-corpus/arm_01/" + dir_name
            if os.path.exists(data_output_path + "/all_action_id.json"):
                all_action_id = self.load_dict(data_output_path + "/all_action_id.json")
                data_all2unique = self.load_dict(data_output_path + "/data_all2unique.json")
                self.all_action_id_dict[name_en] = [all_action_id, data_all2unique]

    def load_json(self, path):
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        return data

    def load_dict(self, path):
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            data_dict = json.loads(data)
            return data_dict

    def parse_xml_to_anytree(self, xml_code):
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

    def any_tree_to_html(self, node, layer, clickable_label):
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
                results += self.any_tree_to_html(child, layer + 1, clickable_label)

        return results

    def box_actions_generate(self, html, xml):
        # 初始化列表
        inputs = []
        icons = []
        bounds = []
        anytree_root = self.parse_xml_to_anytree(xml)
        new_html = self.any_tree_to_html(anytree_root, 0, None)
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

    def process_short_action_long_action(self, answer, html2action):  # 将模型输入的指令转化为实际格式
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

    def backtrack(self, response, output, output_dir_path, eposide_path, curr_path, all_action_id, data_all2unique, current_text_list):
        if response.startswith("STATUS"):
            return False
        if response.startswith("scroll"):
            return False

        with open(output_dir_path + "/" + curr_path + "-xml.txt", 'r', encoding='utf-8') as f:
            xml_before = f.read().strip()
        with open(output_dir_path + "/" + curr_path + "-html.txt", 'r', encoding='utf-8') as f:
            html_before = f.read().strip()
        icons_before, inputs_before, bounds_before, html2action_before = self.box_actions_generate(html_before, xml_before)

        action_space = []
        for key in html2action_before:
            if key.startswith("<ref>"):
                action_space.append("input(" + key + ",)")
            else:
                action_space.append(key)
        try:
            long_action1 = self.process_short_action_long_action(response, html2action_before)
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

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: Dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""
        Removes the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        labels = inputs["labels"] if "labels" in inputs else None
        if self.args.predict_with_generate:
            assert self.tokenizer.padding_side == "left", "This method only accepts left-padded tensor."
            labels = labels.detach().clone() if labels is not None else None  # backup labels
            prompt_len, label_len = inputs["input_ids"].size(-1), inputs["labels"].size(-1)
            if prompt_len > label_len:
                inputs["labels"] = self._pad_tensors_to_target_len(inputs["labels"], inputs["input_ids"])
            if label_len > prompt_len:  # truncate the labels instead of padding the inputs (llama2 fp16 compatibility)
                inputs["labels"] = inputs["labels"][:, :prompt_len]

        loss, generated_tokens, _ = super().prediction_step(  # ignore the returned labels (may be truncated)
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, :prompt_len] = self.tokenizer.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    @override
    def compute_loss(self, model, inputs, return_outputs=False):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """

        # if self.is_world_process_zero():
        #    print("########################compute_loss#####################")
        #    print("inputs")
        #    print(inputs.keys()) #dict_keys(['input_ids', 'attention_mask', 'labels', 'pixel_values', 'image_grid_thw', 'batch_images_encode'])
        input_labels = inputs["labels"].detach().cpu()
        if "batch_images_encode" in inputs:
            batch_images_encode = inputs.pop("batch_images_encode", None)
        else:
            batch_images_encode = None

        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        outputs = model(**inputs)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.

        generator_flag = True
        judger_flag = True

        image_list = self.tokenizer.batch_decode(batch_images_encode, skip_special_tokens=True)  # ['/mnt/c3-corpus/arm_01/anjuke_graph_8149/anjuke0_2_76_960_1370/anjuke0_2_76-screen.png']

        start_labels_list = torch.nonzero(input_labels[0] != -100)  # tensor([[2456],[2457],[2458],[2459]])
        start_index = start_labels_list[0]  # 2456
        # end_index1=start_labels_list[-1]
        batch_before = inputs["input_ids"][:, :start_index]
        batch_after = inputs["input_ids"][:, start_index:]

        input_text_id = self.tokenizer.batch_decode(inputs["input_ids"], skip_special_tokens=True)

        before_text = self.tokenizer.batch_decode(batch_before, skip_special_tokens=True)  # ['system\nYou are a helpful assistant.\nuser\n你可以使用的动作为：click(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)\nclick(<ref>在售楼盘</ref><box>[172,530][276,560]</box>)\nclick(<ref>最新取证</ref><box>[308,530][412,560]</box>)\nclick(<ref>已开盘</ref><box>[457,530][535,560]</box>)\nclick(<ref>小面积</ref><box>[593,530][671,560]</box>)\nscroll(<box>[0,572][720,836]</box>,up)\nscroll(<box>[0,572][720,836]</box>,down)\nscroll(<box>[0,572][720,836]</box>,left)\nscroll(<box>[0,572][720,836]</box>,right)\nclick(<ref>购房资格</ref><box>[40,652][136,685]</box>)\nclick(<ref>房贷计算</ref><box>[176,652][272,685]</box>)\nclick(<ref>贷款比例</ref><box>[312,652][408,685]</box>)\nclick(<ref>地图找房</ref><box>[448,652][544,685]</box>)\nclick(<ref>Image</ref><box>[646,576][674,600]</box>)\nclick(<ref>开盘日历</ref><box>[584,652][680,685]</box>)\nclick(<ref>我要装修</ref><box>[40,785][136,816]</box>)\nclick(<ref>免费验房</ref><box>[176,785][272,816]</box>)\nclick(<ref>Image</ref><box>[374,709][402,733]</box>)\nclick(<ref>区域热度</ref><box>[312,785][408,816]</box>)\nclick(<ref>Image</ref><box>[510,709][538,733]</box>)\nclick(<ref>购房政策</ref><box>[448,785][544,816]</box>)\nclick(<ref>购房指南</ref><box>[584,785][680,816]</box>)\nclick(<ref>住建部长：支持不同所有制房企合理融资需求</ref><box>[208,884][630,932]</box>)\nscroll(<box>[0,968][720,1184]</box>,up)\nscroll(<box>[0,968][720,1184]</box>,down)\nscroll(<box>[0,968][720,1184]</box>,left)\nscroll(<box>[0,968][720,1184]</box>,right)\nclick(<ref>楼盘热榜</ref><box>[336,987][516,1015]</box>)\nclick(<ref>大家都在看的热门盘</ref><box>[308,1019][516,1047]</box>)\nclick(<ref>特价房专区</ref><box>[336,1085][516,1113]</box>)\nclick(<ref>限时抢 好房源优惠价</ref><box>[308,1117][516,1145]</box>)\nclick(<ref>活动优惠</ref><box>[336,1183][516,1184]</box>)\nclick(<ref>视频看房</ref><box>[588,987][720,1015]</box>)\nclick(<ref>实地拍摄 真实保障</ref><box>[560,1019][720,1047]</box>)\nclick(<ref>3D售楼处</ref><box>[588,1085][720,1113]</box>)\nclick(<ref>看房黑科技</ref><box>[560,1117][720,1145]</box>)\nclick(<ref>开年特惠季</ref><box>[588,1183][720,1184]</box>)\nclick(<ref>nothing</ref><box>[20,60][80,132]</box>)\nclick(<ref>地图</ref><box>[546,67][630,125]</box>)\nclick(<ref>nothing</ref><box>[640,66][700,126]</box>)\nclick(<ref>21</ref><box>[664,66][700,96]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[40,148][680,220]</box>,)\nclick(<ref>请输入楼盘名或地址</ref><box>[40,148][680,220]</box>)\n你需要完成如下任务：帮我查找并浏览最新取得预售许可的新房楼盘，并搜索具体的房地产信息。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\nassistant\n']
        after_text = self.tokenizer.batch_decode(batch_after, skip_special_tokens=True)  # ['click(<ref>最新取证</ref><box>[308,530][412,560]</box>)']

        html_text = before_text[0].split("\nuser\n")[1].split("\nassistant\n")[0]

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image_list[0], },
            {"type": "text", "text": "<image>" + html_text},
            ], }]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        generate_inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        generate_inputs = generate_inputs.to(f"cuda")

        try:
            generated_ids = model.generate(**generate_inputs, max_new_tokens=256)
            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(generate_inputs.input_ids, generated_ids)]
            output_text = self.tokenizer.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            response = output_text[0]
        except Exception as e:
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!model!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"Error: {e}")
            print("generate_inputs")
            print(generate_inputs)
            print(image_list[0])
            # print("<image>"+html_text)
            output_text = ['STATUS_TASK_COMPLETE']
            response = output_text[0]
            generator_flag = False

        prompt_judgment_align = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n" + response + "\n最终判断：下一步动作是否有助于完成任务? (yes or no)"

        html_text1 = html_text + "\n" + prompt_judgment_align

        messages_judge = [{"role": "user",
            "content": [
                {"type": "image", "image": image_list[0], },
                {"type": "text", "text": "<image>" + html_text1},
                ], }]

        text_judge = self.processor.apply_chat_template(
            messages_judge, tokenize=False, add_generation_prompt=True
        )

        image_inputs_judge, video_inputs_judge = process_vision_info(messages_judge)
        inputs_judge = self.processor(
            text=[text_judge],
            images=image_inputs_judge,
            videos=video_inputs_judge,
            padding=True,
            return_tensors="pt",
        )
        inputs_judge = inputs_judge.to('cuda')

        generated_ids_judge = self.judge_model.generate(**inputs_judge, max_new_tokens=256)
        # generated_ids_judge.detach().cpu()
        generated_ids_judge_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs_judge.input_ids, generated_ids_judge)]
        output_text_judge = self.processor.batch_decode(
            generated_ids_judge_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        try:
            response_judge = output_text_judge[0]

        except Exception as e:
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!judge_model!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"Error: {e}")
            # print("text_judge")
            # print(text_judge)
            # print("inputs_judge")
            # print(inputs_judge)
            response_judge = "yes"
        # generated_ids_judge = self.judge_model.generate(**inputs_judge, max_new_tokens=256)

        try:
            generated_ids_judge1 = self.judge_model.generate(**generate_inputs, max_new_tokens=256)
            # generated_ids_judge.detach().cpu()
            generated_ids_judge_trimmed1 = [out_ids[len(in_ids):] for in_ids, out_ids in zip(generate_inputs.input_ids, generate_inputs)]
            output_text_judge1 = self.processor.batch_decode(
                generated_ids_judge_trimmed1, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            response_judge1 = output_text_judge1[0]
        except Exception as e:
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!model as judge_model wrong!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            print(f"Error: {e}")
            # print("text_judge")
            # print(text_judge)
            # print("inputs_judge")
            # print(inputs_judge)
            response_judge1 = "error"

        #

        '''

        image_path=image_list[0]
        output_dir_path="/".join(image_path.split("/")[:-1])
        data_output_path="/".join(image_path.split("/")[:-2])
        eposide_path=image_path.split("/")[-2]
        curr_path=image_path.split("/")[-1].split("-screen")[0]
        next_path=image_path.split("/")[-1].split("-screen")[0]

        name_en=curr_path.split("0")[0]
        all_action_id=self.all_action_id_dict[name_en][0]
        data_all2unique=self.all_action_id_dict[name_en][1]
        keyword_list=self.app_parameters_dict[name_en][1]
        backtrack_flag=self.backtrack(response,after_text[0],output_dir_path,eposide_path,curr_path,all_action_id,data_all2unique,keyword_list)
        '''
        if self.is_world_process_zero():
            print("########################batch_images_encode#####################")
            print("image_list")
            print(image_list)
            print("generated")
            print(output_text)  # ['各项任务STATUS_TASK_COMPLETE']

            print("ground")
            print(after_text)
            print("response_judge")
            print(response_judge)
            print("response_judge1")
            print(response_judge1)

            print("generate_inputs")
            print(generate_inputs.keys())
            for x in generate_inputs.keys():
                print(x)
                print(generate_inputs[x].size())
                print(type(generate_inputs[x]))

            print("inputs_judge")
            print(inputs_judge.keys())
            for x in inputs_judge.keys():
                print(x)
                print(inputs_judge[x].size())
                print(type(inputs_judge[x]))

        #    print(inputs.keys()) #dict_keys(['input_ids', 'attention_mask', 'labels', 'pixel_values', 'image_grid_thw', 'batch_images_encode'])
            # print("html_text")
            # print("<image>"+html_text)

        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if _is_peft_model(unwrapped_model):
                model_name = unwrapped_model.base_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            if model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        if self.is_world_process_zero():
            print("loss")
            print(loss)  # None

        if "no" in response_judge:
            loss += 0.1

            if self.is_world_process_zero():
                print("loss_backtrack")
                print(loss)  # None
        return (loss, outputs) if return_outputs else loss

    def _pad_tensors_to_target_len(self, src_tensor: "torch.Tensor", tgt_tensor: "torch.Tensor") -> "torch.Tensor":
        r"""
        Pads the tensor to the same length as the target tensor.
        """
        assert self.tokenizer.pad_token_id is not None, "Pad token is required."
        padded_tensor = self.tokenizer.pad_token_id * torch.ones_like(tgt_tensor)
        padded_tensor[:, -src_tensor.shape[-1]:] = src_tensor  # adopt left-padding
        return padded_tensor.contiguous()  # in contiguous memory

    def save_predictions(self, dataset: "Dataset", predict_results: "PredictionOutput") -> None:
        r"""
        Saves model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.tokenizer.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX, predict_results.predictions, self.tokenizer.pad_token_id
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.tokenizer.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0]:], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.tokenizer.batch_decode(dataset["input_ids"], skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds = self.tokenizer.batch_decode(preds, skip_special_tokens=True)

        with open(output_prediction_file, "w", encoding="utf-8") as writer:
            res: List[str] = []
            for text, label, pred in zip(decoded_inputs, decoded_labels, decoded_preds):
                res.append(json.dumps({"prompt": text, "label": label, "predict": pred}, ensure_ascii=False))

            writer.write("\n".join(res))
