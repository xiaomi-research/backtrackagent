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
from torch import nn
from transformers import Seq2SeqTrainer, AutoProcessor
from typing_extensions import override
from qwen_vl_utils import process_vision_info

from ...extras.constants import IGNORE_INDEX
from ...extras.logging import get_logger
from ..callbacks import PissaConvertCallback, SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments

from .action_space_check import *
logger = get_logger(__name__)


class CustomSeq2SeqLossTrainerbox_actions_generateWithkey(Seq2SeqTrainer):
    r"""
    Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE.
    """

    def __init__(
        self, finetuning_args: "FinetuningArguments", processor: Optional["ProcessorMixin"], **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))
        self.processor = AutoProcessor.from_pretrained("/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1217_ActionSpace_e3/checkpoint-6087/")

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
                all_action_id = load_dict(data_output_path + "/all_action_id.json")
                data_all2unique = load_dict(data_output_path + "/data_all2unique.json")
                self.all_action_id_dict[name_en] = [all_action_id, data_all2unique]

    def load_json(self, path):
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        return data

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
            click_word = params[0].strip()
            for key, value in html2action.items():
                if key == click_word:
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
            try:
                input_box = answer.split("<box>")[1].split("</box>")[0]
            except BaseException:
                return answer
            for key, value in html2action.items():
                if value.startswith("<input"):
                    try:
                        input_key = key.split("<box>")[1].split("</box>")[0]
                        if input_box == input_key:
                            return f"{action_command}({value}, {input_word})"
                    except BaseException:
                        continue
        return answer

    def backtrack(self, response, output, output_dir_path, eposide_path, curr_path, all_action_id, data_all2unique, current_text_list):
        if response.startswith("STATUS"):
            return False
        if response.startswith("scroll"):
            return False
        if response == output:
            return False

        with open(output_dir_path + "/" + curr_path + "-xml.txt", 'r', encoding='utf-8') as f:
            xml_before = f.read().strip()
        with open(output_dir_path + "/" + curr_path + "-html.txt", 'r', encoding='utf-8') as f:
            html_before = f.read().strip()
        icons_before, inputs_before, bounds_before, html2action_before = box_actions_generate(html_before, xml_before, current_text_list)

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
        '''
        if self.is_world_process_zero():
            print("response")
            print(response)
            print("html2action_before")
            print(html2action_before)
            print("long_action1")
            print(long_action1)
            print("len(all_action_id))")
            print(len(all_action_id))
        '''
        if long_action1 not in all_action_id:
            # print("long_action1 not in all_action_id:")
            return True
        action_id = all_action_id[long_action1]

        next_page = curr_path + "_" + str(action_id)

        # print("next_page")
        # print(next_page)
        if next_page in data_all2unique:
            return False
            if data_all2unique[next_page] == next_page:  # assert data_all2unique[next_page2]==next_page2, 这个会失败，因为当时选的时候就没有选unique的页面，这是一个失误
                return False
            else:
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

        generated_ids = model.generate(**generate_inputs, max_new_tokens=256)
        generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(generate_inputs.input_ids, generated_ids)]
        output_text = self.tokenizer.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        response = output_text[0]

        image_path = image_list[0]
        output_dir_path = "/".join(image_path.split("/")[:-1])
        data_output_path = "/".join(image_path.split("/")[:-2])
        eposide_path = image_path.split("/")[-2]
        curr_path = image_path.split("/")[-1].split("-screen")[0]
        next_path = image_path.split("/")[-1].split("-screen")[0]

        name_en = curr_path.split("0")[0]
        all_action_id = self.all_action_id_dict[name_en][0]
        data_all2unique = self.all_action_id_dict[name_en][1]
        keyword_list = self.app_parameters_dict[name_en][1]
        backtrack_flag = self.backtrack(response, after_text[0], output_dir_path, eposide_path, curr_path, all_action_id, data_all2unique, keyword_list)

        if self.is_world_process_zero():
            print("########################batch_images_encode#####################")
            print("image_list")
            print(image_list)
            print("generated")
            print(output_text)  # ['各项任务STATUS_TASK_COMPLETE']

            print("ground")
            print(after_text)
            print("backtrack_flag")
            print(backtrack_flag)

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

        if backtrack_flag:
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


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""
    Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE.
    """

    def __init__(
        self, finetuning_args: "FinetuningArguments", processor: Optional["ProcessorMixin"], **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.finetuning_args = finetuning_args

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.pissa_convert:
            self.add_callback(PissaConvertCallback)

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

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

        # if self.is_world_process_zero():
        #    print("########################loss#####################")
        #    print("loss")
        #    print(loss)#None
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
