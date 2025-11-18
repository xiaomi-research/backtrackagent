# Copyright 2024 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's TRL library.
# https://github.com/huggingface/trl/blob/v0.8.0/trl/trainer/ppo_trainer.py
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

import math
import os
import sys
import warnings
from types import MethodType
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch
from accelerate.utils import DistributedDataParallelKwargs
from tqdm import tqdm
from transformers import GenerationConfig, Trainer, TrainerControl, TrainerState
from transformers.optimization import get_scheduler
from transformers.trainer import DEFAULT_CALLBACKS
from transformers.trainer_callback import CallbackHandler
from transformers.trainer_pt_utils import remove_dummy_checkpoint
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.utils import SAFE_WEIGHTS_NAME, WEIGHTS_NAME
from trl import PPOConfig, PPOTrainer
from trl.core import PPODecorators, logprobs_from_logits
from trl.models.utils import unwrap_model_for_generation
from typing_extensions import override

from ...extras.logging import get_logger
from ...extras.misc import AverageMeter, count_parameters, get_current_device, get_logits_processor
from ..callbacks import FixValueHeadModelCallback, SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler
from .ppo_utils import dump_layernorm, get_rewards_from_server, replace_model, restore_layernorm
from qwen_vl_utils import process_vision_info

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import (
        DataCollatorWithPadding,
        PreTrainedTokenizer,
        ProcessorMixin,
        Seq2SeqTrainingArguments,
        TrainerCallback,
    )
    from trl import AutoModelForCausalLMWithValueHead

    from ...hparams import FinetuningArguments, GeneratingArguments, ModelArguments


logger = get_logger(__name__)


class CustomPPOTrainer(PPOTrainer, Trainer):
    r"""
    Inherits PPOTrainer.
    """

    def __init__(
        self,
        model_args: "ModelArguments",
        training_args: "Seq2SeqTrainingArguments",
        finetuning_args: "FinetuningArguments",
        generating_args: "GeneratingArguments",
        callbacks: Optional[List["TrainerCallback"]],
        model: "AutoModelForCausalLMWithValueHead",
        reward_model: Optional["AutoModelForCausalLMWithValueHead"],
        ref_model: Optional["AutoModelForCausalLMWithValueHead"],
        tokenizer: "PreTrainedTokenizer",
        processor: Optional["ProcessorMixin"],
        data_collator: "DataCollatorWithPadding",
        train_dataset: Optional["Dataset"] = None,
        eval_dataset: Optional["Dataset"] = None,
    ) -> None:
        if eval_dataset is not None:
            raise NotImplementedError("PPOTrainer does not support eval dataset yet.")

        backward_batch_size = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
        ppo_config = PPOConfig(
            model_name=model_args.model_name_or_path,
            learning_rate=training_args.learning_rate,
            mini_batch_size=training_args.per_device_train_batch_size,
            batch_size=backward_batch_size * finetuning_args.ppo_buffer_size,
            gradient_accumulation_steps=training_args.gradient_accumulation_steps,
            ppo_epochs=finetuning_args.ppo_epochs,
            max_grad_norm=training_args.max_grad_norm,
            seed=training_args.seed,
            optimize_device_cache=True,
            target=finetuning_args.ppo_target,
            use_score_scaling=finetuning_args.ppo_score_norm,
            use_score_norm=finetuning_args.ppo_score_norm,
            whiten_rewards=finetuning_args.ppo_whiten_rewards,
            accelerator_kwargs={"step_scheduler_with_optimizer": False},
            log_with=training_args.report_to[0] if training_args.report_to else None,
            project_kwargs={"logging_dir": training_args.logging_dir},
        )

        # Add deepspeed config
        if training_args.deepspeed_plugin is not None:
            ppo_config.accelerator_kwargs["kwargs_handlers"] = [
                DistributedDataParallelKwargs(find_unused_parameters=training_args.ddp_find_unused_parameters)
            ]
            ppo_config.accelerator_kwargs["deepspeed_plugin"] = training_args.deepspeed_plugin
            if ppo_config.log_with is not None:
                logger.warning("PPOTrainer cannot use external logger when DeepSpeed is enabled.")
                ppo_config.log_with = None

        # Create optimizer and scheduler
        if training_args.max_steps > 0:
            num_training_steps = training_args.max_steps
        else:
            total_train_batch_size = backward_batch_size * finetuning_args.ppo_buffer_size * training_args.world_size
            num_training_steps = training_args.num_train_epochs * math.ceil(
                len(train_dataset) / total_train_batch_size
            )

        optimizer = self.create_optimizer(model, training_args, finetuning_args)
        scheduler = self.create_scheduler(training_args, num_training_steps, optimizer)

        PPOTrainer.__init__(
            self,
            config=ppo_config,
            model=model,
            ref_model=ref_model,
            tokenizer=tokenizer,
            dataset=train_dataset,
            optimizer=optimizer,
            data_collator=data_collator,
            lr_scheduler=scheduler,
        )

        self.args = training_args
        self.model_args = model_args
        self.finetuning_args = finetuning_args
        self.reward_model = reward_model
        self.current_device = get_current_device()  # patch for deepspeed training

        self.generation_config = GenerationConfig(
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=[self.tokenizer.eos_token_id] + self.tokenizer.additional_special_tokens_ids,
            **generating_args.to_dict(),
        )

        self.state = TrainerState()
        self.control = TrainerControl()
        self.is_deepspeed_enabled = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None
        callbacks = DEFAULT_CALLBACKS if callbacks is None else DEFAULT_CALLBACKS + callbacks
        self.callback_handler = CallbackHandler(
            callbacks, self.accelerator.unwrap_model(self.model), self.tokenizer, self.optimizer, self.lr_scheduler
        )
        if self.args.max_steps > 0:
            logger.info("max_steps is given, it will override any value given in num_train_epochs")

        self.amp_context = torch.autocast(self.current_device.type)
        warnings.simplefilter("ignore")  # remove gc warnings on ref model

        if finetuning_args.reward_model_type == "full":
            if self.is_deepspeed_enabled:
                if not (
                    getattr(reward_model.pretrained_model, "is_loaded_in_8bit", False)
                    or getattr(reward_model.pretrained_model, "is_loaded_in_4bit", False)
                ):  # quantized models are already set on the correct device
                    self.reward_model = self._prepare_deepspeed(self.reward_model)
            else:
                self.reward_model = self.accelerator.prepare_model(self.reward_model, evaluation_mode=True)

        self.add_callback(FixValueHeadModelCallback)

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

    def ppo_train(self, resume_from_checkpoint: Optional[str] = None) -> None:
        r"""
        Implements training loop for the PPO stage, like _inner_training_loop() in Huggingface's Trainer.
        """
        if resume_from_checkpoint is not None:
            raise ValueError("`resume_from_checkpoint` will be supported in the future version.")

        total_train_batch_size = (
            self.args.per_device_train_batch_size
            * self.args.gradient_accumulation_steps
            * self.finetuning_args.ppo_buffer_size
            * self.args.world_size
        )
        if self.args.max_steps > 0:
            num_examples = total_train_batch_size * self.args.max_steps
            num_train_epochs = sys.maxsize
            max_steps = self.args.max_steps
            steps_in_epoch = self.args.max_steps
        else:
            len_dataloader = len(self.dataloader)
            num_examples = len(self.dataset)
            num_train_epochs = self.args.num_train_epochs
            max_steps = math.ceil(num_train_epochs * len_dataloader)
            steps_in_epoch = len_dataloader

        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        if self.is_world_process_zero():
            logger.info("***** Running training *****")
            logger.info("  Num examples = {:,}".format(num_examples))
            logger.info("  Num Epochs = {:,}".format(num_train_epochs))
            logger.info("  Instantaneous batch size per device = {:,}".format(self.args.per_device_train_batch_size))
            logger.info(
                "  Total train batch size (w. parallel, buffer, distributed & accumulation) = {:,}".format(
                    total_train_batch_size
                )
            )
            logger.info("  Gradient Accumulation steps = {:,}".format(self.args.gradient_accumulation_steps))
            logger.info("  Num optimization epochs per batch = {:,}".format(self.finetuning_args.ppo_epochs))
            logger.info("  Total training steps = {:,}".format(max_steps))
            logger.info("  Number of trainable parameters = {:,}".format(count_parameters(self.model)[0]))

        dataiter = iter(self.dataloader)
        loss_meter = AverageMeter()
        reward_meter = AverageMeter()
        self.callback_handler.on_train_begin(self.args, self.state, self.control)

        for step in tqdm(range(max_steps), disable=not self.is_local_process_zero()):
            try:
                batch = next(dataiter)
            except StopIteration:
                dataiter = iter(self.dataloader)
                batch = next(dataiter)

            if self.is_world_process_zero():
                logger.info("\n***** batch*****")
                print(batch)
                print(batch.keys())

            # Get inputs
            self.model.eval()
            self.tokenizer.padding_side = "right"  # change padding side
            queries, responses, rewards = [], [], []
            for idx in range(0, self.config.batch_size, self.config.mini_batch_size):
                mini_batch_queries, mini_batch_responses = self.get_inputs(
                    batch[idx: idx + self.config.mini_batch_size]
                )
                mini_batch_rewards = self.get_rewards(mini_batch_queries, mini_batch_responses)
                queries.extend(mini_batch_queries)
                responses.extend(mini_batch_responses)
                rewards.extend(mini_batch_rewards)

            # Run PPO step
            self.model.train()
            stats = self.step(queries, responses, rewards)
            self.tokenizer.padding_side = "left"  # restore padding side
            loss_meter.update(float(stats["ppo/loss/total"]), n=len(rewards))
            reward_meter.update(torch.stack(rewards).mean().item(), n=len(rewards))

            if self.config.log_with is not None:
                try:
                    batch["query"] = self.tokenizer.batch_decode(queries, skip_special_tokens=True)
                    batch["response"] = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
                    self.log_stats(stats, batch, rewards)
                except Exception:
                    logger.warning("Failed to save stats due to unknown errors.")

            self.state.global_step += 1
            self.callback_handler.on_step_end(self.args, self.state, self.control)

            if self.is_local_process_zero() and (step + 1) % self.args.logging_steps == 0:
                logs = dict(
                    loss=round(loss_meter.avg, 4),
                    reward=round(reward_meter.avg, 4),
                    learning_rate=stats["ppo/learning_rate"],
                    epoch=round(step / steps_in_epoch, 2),
                )
                tqdm.write(str(logs))
                logs["step"] = step
                self.state.log_history.append(logs)
                self.callback_handler.on_log(self.args, self.state, self.control, logs)
                loss_meter.reset()
                reward_meter.reset()

            if (step + 1) % self.args.save_steps == 0:  # save checkpoint
                self.save_model(
                    os.path.join(self.args.output_dir, "{}-{}".format(PREFIX_CHECKPOINT_DIR, self.state.global_step))
                )
                self.callback_handler.on_save(self.args, self.state, self.control)

            if self.control.should_epoch_stop or self.control.should_training_stop:
                break

        self.callback_handler.on_train_end(self.args, self.state, self.control)

    @override
    def create_optimizer(
        self,
        model: "AutoModelForCausalLMWithValueHead",
        training_args: "Seq2SeqTrainingArguments",
        finetuning_args: "FinetuningArguments",
    ) -> "torch.optim.Optimizer":
        optimizer = create_custom_optimizer(model, training_args, finetuning_args)
        if optimizer is None:
            decay_params, nodecay_params = [], []
            decay_param_names = self.get_decay_parameter_names(model)
            for name, param in model.named_parameters():
                if param.requires_grad:
                    if name in decay_param_names:
                        decay_params.append(param)
                    else:
                        nodecay_params.append(param)

            optim_class, optim_kwargs = Trainer.get_optimizer_cls_and_kwargs(training_args)
            param_groups = [
                dict(params=nodecay_params),
                dict(params=decay_params, weight_decay=training_args.weight_decay),
            ]
            optimizer = optim_class(param_groups, **optim_kwargs)

        return optimizer

    @override
    def create_scheduler(
        self, training_args: "Seq2SeqTrainingArguments", num_training_steps: int, optimizer: "torch.optim.Optimizer"
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(training_args, num_training_steps, optimizer)
        lr_scheduler = get_scheduler(
            training_args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=training_args.get_warmup_steps(num_training_steps),
            num_training_steps=num_training_steps,
        )
        return lr_scheduler

    @torch.no_grad()
    def get_inputs(self, batch: Dict[str, "torch.Tensor"]) -> Tuple[List["torch.Tensor"], List["torch.Tensor"]]:
        r"""
        Generates model's responses given queries.
        """
        if self.is_world_process_zero():
            print("**************get_inputs********************")
            print(batch)  # {'input_ids': tensor([[151643, 151643, 151643,  ..., 151644,  77091,    198]], device='cuda:0'), 'attention_mask': tensor([[0, 0, 0,  ..., 1, 1, 1]], device='cuda:0')}
            print(batch["input_ids"].size())  # torch.Size([1, 2644])
            print(batch["attention_mask"].size())  # torch.Size([1, 2644])

        if batch["input_ids"].size(0) == 1:  # handle llama2 ppo with gradient accumulation > 1
            start_index = (batch["input_ids"][0] != self.tokenizer.pad_token_id).nonzero()[0].item()
            for k, v in batch.items():
                batch[k] = v[:, start_index:]

        with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
            unwrapped_model: "AutoModelForCausalLMWithValueHead" = self.accelerator.unwrap_model(self.model)
            if self.model_args.upcast_layernorm:
                layernorm_params = dump_layernorm(unwrapped_model)

            generate_output: "torch.Tensor" = unwrapped_model.generate(
                generation_config=self.generation_config, logits_processor=get_logits_processor(), **batch
            )
            if self.model_args.upcast_layernorm:
                restore_layernorm(unwrapped_model, layernorm_params)

        query = batch["input_ids"].detach().cpu()
        response = generate_output[:, batch["input_ids"].size(-1):].detach().cpu()
        if self.is_world_process_zero():
            print("**************get_inputs********************")
            decode_query = self.tokenizer.batch_decode(query, skip_special_tokens=False)  # ['system\nYou are a helpful assistant.\nuser\n你可以使用的动作为：click(<ref>nothing</ref><box>[20,48][80,144]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>,)\nclick(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>)\nclick(<ref>地图</ref><box>[536,48][630,144]</box>)\nclick(<ref>nothing</ref><box>[640,48][700,144]</box>)\nclick(<ref>区域</ref><box>[29,168][115,206]</box>)\nclick(<ref>价格</ref><box>[173,168][259,206]</box>)\nclick(<ref>户型</ref><box>[317,168][403,206]</box>)\nclick(<ref>更多</ref><box>[461,168][547,206]</box>)\nclick(<ref>排序</ref><box>[603,168][659,206]</box>)\nscroll(<box>[0,230][720,302]</box>,up)\nscroll(<box>[0,230][720,302]</box>,down)\nscroll(<box>[0,230][720,302]</box>,left)\nscroll(<box>[0,230][720,302]</box>,right)\nclick(<ref>现房</ref><box>[60,230][108,286]</box>)\nclick(<ref>国企开发</ref><box>[168,230][264,286]</box>)\nclick(<ref>积分不限</ref><box>[324,230][420,286]</box>)\nclick(<ref>热门楼盘</ref><box>[480,230][576,286]</box>)\nclick(<ref>日照模拟</ref><box>[636,230][720,286]</box>)\nscroll(<box>[0,302][720,1184]</box>,up)\nscroll(<box>[0,302][720,1184]</box>,down)\nscroll(<box>[0,302][720,1184]</box>,left)\nscroll(<box>[0,302][720,1184]</box>,right)\nclick(<ref>在售</ref><box>[304,323][364,355]</box>)\nclick(<ref>长嘉汇</ref><box>[374,318][680,360]</box>)\nclick(<ref>南岸  南滨路</ref><box>[304,370][424,400]</box>)\nclick(<ref>住宅  96-174㎡</ref><box>[450,370][680,400]</box>)\nclick(<ref>22000元/m²</ref><box>[304,400][471,462]</box>)\nclick(<ref>项目在建</ref><box>[304,462][416,494]</box>)\nclick(<ref>购物中心</ref><box>[426,462][538,494]</box>)\nclick(<ref>商业街</ref><box>[548,462][636,494]</box>)\nclick(<ref>在售</ref><box>[304,579][364,611]</box>)\nclick(<ref>俊峰山万里</ref><box>[374,574][680,616]</box>)\nclick(<ref>沙坪坝  石井坡</ref><box>[304,626][446,656]</box>)\nclick(<ref>别墅  109-125㎡</ref><box>[472,626][680,656]</box>)\nclick(<ref>258万元/套起</ref><box>[304,656][471,718]</box>)\nclick(<ref>现房</ref><box>[304,718][368,750]</box>)\nclick(<ref>一房一价</ref><box>[378,718][490,750]</box>)\nclick(<ref>西区</ref><box>[500,718][564,750]</box>)\nclick(<ref>在售</ref><box>[304,835][364,867]</box>)\nclick(<ref>东亚白云湖</ref><box>[374,830][680,872]</box>)\nclick(<ref>璧山  璧山区</ref><box>[304,882][424,912]</box>)\nclick(<ref>住宅/别墅  92-590㎡</ref><box>[450,882][680,912]</box>)\nclick(<ref>6200元/m²</ref><box>[304,912][450,974]</box>)\nclick(<ref>VR看房</ref><box>[304,974][398,1006]</box>)\nclick(<ref>大型社区</ref><box>[408,974][520,1006]</box>)\nclick(<ref>改善置业</ref><box>[530,974][642,1006]</box>)\nclick(<ref>科学城西湖山匠著</ref><box>[342,1026][534,1054]</box>)\nclick(<ref>在售</ref><box>[304,1129][364,1161]</box>)\nclick(<ref>龙湖長滩原麓</ref><box>[374,1124][680,1166]</box>)\nclick(<ref>两江新区  龙兴</ref><box>[304,1176][446,1184]</box>)\nclick(<ref>住宅/别墅  124-143㎡</ref><box>[472,1176][680,1184]</box>)\n你需要完成如下任务：帮我找到重庆地区的新房楼盘信息，并查看“中海璟里”楼盘的详细信息。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\nclick(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)\nassistant\n']
            decode_responses = self.tokenizer.batch_decode(response, skip_special_tokens=False)  # ["input(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>,  '房产搜索')"]
            print(decode_query)
            print(decode_responses)
            print(query)
            print(response)
            # ["<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>你可以使用的动作为：scroll(<box>[0,0][720,1184]</box>,up)\nscroll(<box>[0,0][720,1184]</box>,down)\nscroll(<box>[0,0][720,1184]</box>,left)\nscroll(<box>[0,0][720,1184]</box>,right)\nscroll(<box>[0,0][720,540]</box>,up)\nscroll(<box>[0,0][720,540]</box>,down)\nscroll(<box>[0,0][720,540]</box>,left)\nscroll(<box>[0,0][720,540]</box>,right)\nclick(<ref>3D沙盘</ref><box>[139,450][227,482]</box>)\nclick(<ref>楼盘讲解</ref><box>[235,450][339,482]</box>)\nclick(<ref>VR</ref><box>[347,450][396,482]</box>)\nclick(<ref>楼盘图</ref><box>[404,450][488,482]</box>)\nclick(<ref>区位图</ref><box>[496,450][580,482]</box>)\nclick(<ref>共90张</ref><box>[606,444][700,488]</box>)\nclick(<ref>1v1全面讲解 边看边聊</ref><box>[222,663][518,701]</box>)\nclick(<ref>立即看房</ref><box>[534,652][678,713]</box>)\nclick(<ref>更多信息</ref><box>[560,791][680,824]</box>)\nclick(<ref>房贷计算</ref><box>[235,948][331,981]</box>)\nclick(<ref>温江-金马 朗河路中铁城阅湖和庭西北侧约130米</ref><box>[120,1068][660,1111]</box>)\nclick(<ref>入围温江热搜楼盘榜第5名</ref><box>[152,1127][660,1170]</box>)\nclick(<ref>「主城西央企水岸大城」</ref><box>[206,738][514,776]</box>)\nclick(<ref>中铁城颐湖题院</ref><box>[30,797][254,840]</box>)\nclick(<ref>在售</ref><box>[266,803][326,835]</box>)\nclick(<ref>住宅</ref><box>[336,803][396,835]</box>)\nclick(<ref>7950元/m²</ref><box>[561,796][690,842]</box>)\nclick(<ref>楼盘地址：温江 - 金马 朗河路中铁城阅湖和庭西北侧约130米</ref><box>[30,883][530,919]</box>)\nclick(<ref>地理位置</ref><box>[550,886][690,919]</box>)\nclick(<ref>开盘时间：2023.9.16</ref><box>[30,935][279,971]</box>)\nclick(<ref>免费咨询：开发商直营，无中间商</ref><box>[30,987][638,1023]</box>)\nclick(<ref>首付14.6万起不限购</ref><box>[72,1039][324,1069]</box>)\nclick(<ref>向上滑动查看更多</ref><box>[264,1111][456,1144]</box>)\nclick(<ref>68</ref><box>[612,66][646,96]</box>)\nclick(<ref>提问</ref><box>[536,936][700,1024]</box>)\nclick(<ref>关注</ref><box>[40,1127][88,1160]</box>)\nclick(<ref>预约看房</ref><box>[146,1127][242,1160]</box>)\nclick(<ref>微聊</ref><box>[342,1077][406,1120]</box>)\nclick(<ref>快速在线咨询</ref><box>[314,1122][434,1150]</box>)\nclick(<ref>致电售楼处</ref><box>[515,1077][675,1120]</box>)\nclick(<ref>了解更多优惠信息</ref><box>[515,1122][675,1150]</box>)\n你需要完成如下任务：帮我找到关于“房地产信息”关键词的新房楼盘，并查看详细的楼盘图。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[40,148][680,220]</box>,  '房地产信息')\ninput(<ref>请输入楼盘名或地址</ref><box>[30,66][606,126]</box>,  '房地产信息')\nscroll(<box>[0,234][720,1184]</box>,right)<|im_end|>\n<|im_start|>assistant\n"]
            # ['click(<ref>楼盘图</ref><box>[404,450][488,482]</box>)<|im_end|>']
            # tensor([[151644,   8948,    198,  ..., 151644,  77091,    198]])
            # tensor([[  3678,  22726,   1097,     29, 105582,  28029,    522,   1097,   1784,
            #         2011,  30768,     19,     15,     19,     11,     19,     20,     15,
            #         1457,     19,     23,     23,     11,     19,     23,     17,  30961,
            #         2011,   9231, 151645]])

        queries, responses = [], []
        for i in range(len(query)):
            query_start_index = (query[i] != self.tokenizer.pad_token_id).nonzero()[0].item()
            response_indexes = (response[i] != self.tokenizer.pad_token_id).nonzero()

            if len(response_indexes) == 0:  # allow empty response
                response_length = 1
            elif self.tokenizer.eos_token_id == self.tokenizer.pad_token_id:  # include eos token
                response_length = response_indexes[-1].item() + 2
            else:
                response_length = response_indexes[-1].item() + 1

            queries.append(query[i, query_start_index:])  # remove padding from left
            responses.append(response[i, :response_length])  # remove padding from right
            if self.is_world_process_zero():
                print("**************query_start_index********************")
                print(query_start_index)  # 0
                print(response_length)  # 30
                print(len(query[0]))  # 2551
                print(len(responses[0]))  # 30

        return queries, responses

    def prepare_reward_inputs(self, queries: List["torch.Tensor"], responses: List["torch.Tensor"]):
        prompt_reflection = "反思：这并不是您第一次尝试生成下一步动作，之前尝试的下一步动作都失败了。以下是一些之前尝试的下一步动作：\n{next_action}\n请注意，您现在处于轨迹的中间阶段。首先，您需要分析当前状态、已完成的动作和任务，与之前尝试的下一步动作进行对比。接着，您需要生成一个与之前所有下一步动作都不同的新动作。"
        prompt_judgment = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n{next_action}\n最终判断：下一步动作是否有助于完成任务? (yes or no)"
        prompt_judgment_drawbox = "判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\n{next_action}\n下一步动作造成的变化如下：<image>\n最终判断：下一步动作是否有助于完成任务? (yes or no)"

        decode_query = self.tokenizer.batch_decode(queries, skip_special_tokens=False)  # ['system\nYou are a helpful assistant.\nuser\n你可以使用的动作为：click(<ref>nothing</ref><box>[20,48][80,144]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>,)\nclick(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>)\nclick(<ref>地图</ref><box>[536,48][630,144]</box>)\nclick(<ref>nothing</ref><box>[640,48][700,144]</box>)\nclick(<ref>区域</ref><box>[29,168][115,206]</box>)\nclick(<ref>价格</ref><box>[173,168][259,206]</box>)\nclick(<ref>户型</ref><box>[317,168][403,206]</box>)\nclick(<ref>更多</ref><box>[461,168][547,206]</box>)\nclick(<ref>排序</ref><box>[603,168][659,206]</box>)\nscroll(<box>[0,230][720,302]</box>,up)\nscroll(<box>[0,230][720,302]</box>,down)\nscroll(<box>[0,230][720,302]</box>,left)\nscroll(<box>[0,230][720,302]</box>,right)\nclick(<ref>现房</ref><box>[60,230][108,286]</box>)\nclick(<ref>国企开发</ref><box>[168,230][264,286]</box>)\nclick(<ref>积分不限</ref><box>[324,230][420,286]</box>)\nclick(<ref>热门楼盘</ref><box>[480,230][576,286]</box>)\nclick(<ref>日照模拟</ref><box>[636,230][720,286]</box>)\nscroll(<box>[0,302][720,1184]</box>,up)\nscroll(<box>[0,302][720,1184]</box>,down)\nscroll(<box>[0,302][720,1184]</box>,left)\nscroll(<box>[0,302][720,1184]</box>,right)\nclick(<ref>在售</ref><box>[304,323][364,355]</box>)\nclick(<ref>长嘉汇</ref><box>[374,318][680,360]</box>)\nclick(<ref>南岸  南滨路</ref><box>[304,370][424,400]</box>)\nclick(<ref>住宅  96-174㎡</ref><box>[450,370][680,400]</box>)\nclick(<ref>22000元/m²</ref><box>[304,400][471,462]</box>)\nclick(<ref>项目在建</ref><box>[304,462][416,494]</box>)\nclick(<ref>购物中心</ref><box>[426,462][538,494]</box>)\nclick(<ref>商业街</ref><box>[548,462][636,494]</box>)\nclick(<ref>在售</ref><box>[304,579][364,611]</box>)\nclick(<ref>俊峰山万里</ref><box>[374,574][680,616]</box>)\nclick(<ref>沙坪坝  石井坡</ref><box>[304,626][446,656]</box>)\nclick(<ref>别墅  109-125㎡</ref><box>[472,626][680,656]</box>)\nclick(<ref>258万元/套起</ref><box>[304,656][471,718]</box>)\nclick(<ref>现房</ref><box>[304,718][368,750]</box>)\nclick(<ref>一房一价</ref><box>[378,718][490,750]</box>)\nclick(<ref>西区</ref><box>[500,718][564,750]</box>)\nclick(<ref>在售</ref><box>[304,835][364,867]</box>)\nclick(<ref>东亚白云湖</ref><box>[374,830][680,872]</box>)\nclick(<ref>璧山  璧山区</ref><box>[304,882][424,912]</box>)\nclick(<ref>住宅/别墅  92-590㎡</ref><box>[450,882][680,912]</box>)\nclick(<ref>6200元/m²</ref><box>[304,912][450,974]</box>)\nclick(<ref>VR看房</ref><box>[304,974][398,1006]</box>)\nclick(<ref>大型社区</ref><box>[408,974][520,1006]</box>)\nclick(<ref>改善置业</ref><box>[530,974][642,1006]</box>)\nclick(<ref>科学城西湖山匠著</ref><box>[342,1026][534,1054]</box>)\nclick(<ref>在售</ref><box>[304,1129][364,1161]</box>)\nclick(<ref>龙湖長滩原麓</ref><box>[374,1124][680,1166]</box>)\nclick(<ref>两江新区  龙兴</ref><box>[304,1176][446,1184]</box>)\nclick(<ref>住宅/别墅  124-143㎡</ref><box>[472,1176][680,1184]</box>)\n你需要完成如下任务：帮我找到重庆地区的新房楼盘信息，并查看“中海璟里”楼盘的详细信息。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\nclick(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)\nassistant\n']

        decode_responses = self.tokenizer.batch_decode(responses, skip_special_tokens=False)  # ["input(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>,  '房产搜索')"]

        if self.is_world_process_zero():
            print("**************prepare_reward_inputs********************")
            print(decode_query)
            print(decode_responses)
            # ["<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|>---<|image_pad|><|vision_end|>你可以使用的动作为：scroll(<box>[0,0][720,1184]</box>,up)\nscroll(<box>[0,0][720,1184]</box>,down)\nscroll(<box>[0,0][720,1184]</box>,left)\nscroll(<box>[0,0][720,1184]</box>,right)\nscroll(<box>[0,0][720,540]</box>,up)\nscroll(<box>[0,0][720,540]</box>,down)\nscroll(<box>[0,0][720,540]</box>,left)\nscroll(<box>[0,0][720,540]</box>,right)\nclick(<ref>3D沙盘</ref><box>[139,450][227,482]</box>)\nclick(<ref>楼盘讲解</ref><box>[235,450][339,482]</box>)\nclick(<ref>VR</ref><box>[347,450][396,482]</box>)\nclick(<ref>楼盘图</ref><box>[404,450][488,482]</box>)\nclick(<ref>区位图</ref><box>[496,450][580,482]</box>)\nclick(<ref>共90张</ref><box>[606,444][700,488]</box>)\nclick(<ref>1v1全面讲解 边看边聊</ref><box>[222,663][518,701]</box>)\nclick(<ref>立即看房</ref><box>[534,652][678,713]</box>)\nclick(<ref>更多信息</ref><box>[560,791][680,824]</box>)\nclick(<ref>房贷计算</ref><box>[235,948][331,981]</box>)\nclick(<ref>温江-金马 朗河路中铁城阅湖和庭西北侧约130米</ref><box>[120,1068][660,1111]</box>)\nclick(<ref>入围温江热搜楼盘榜第5名</ref><box>[152,1127][660,1170]</box>)\nclick(<ref>「主城西央企水岸大城」</ref><box>[206,738][514,776]</box>)\nclick(<ref>中铁城颐湖题院</ref><box>[30,797][254,840]</box>)\nclick(<ref>在售</ref><box>[266,803][326,835]</box>)\nclick(<ref>住宅</ref><box>[336,803][396,835]</box>)\nclick(<ref>7950元/m²</ref><box>[561,796][690,842]</box>)\nclick(<ref>楼盘地址：温江 - 金马 朗河路中铁城阅湖和庭西北侧约130米</ref><box>[30,883][530,919]</box>)\nclick(<ref>地理位置</ref><box>[550,886][690,919]</box>)\nclick(<ref>开盘时间：2023.9.16</ref><box>[30,935][279,971]</box>)\nclick(<ref>免费咨询：开发商直营，无中间商</ref><box>[30,987][638,1023]</box>)\nclick(<ref>首付14.6万起不限购</ref><box>[72,1039][324,1069]</box>)\nclick(<ref>向上滑动查看更多</ref><box>[264,1111][456,1144]</box>)\nclick(<ref>68</ref><box>[612,66][646,96]</box>)\nclick(<ref>提问</ref><box>[536,936][700,1024]</box>)\nclick(<ref>关注</ref><box>[40,1127][88,1160]</box>)\nclick(<ref>预约看房</ref><box>[146,1127][242,1160]</box>)\nclick(<ref>微聊</ref><box>[342,1077][406,1120]</box>)\nclick(<ref>快速在线咨询</ref><box>[314,1122][434,1150]</box>)\nclick(<ref>致电售楼处</ref><box>[515,1077][675,1120]</box>)\nclick(<ref>了解更多优惠信息</ref><box>[515,1122][675,1150]</box>)\n你需要完成如下任务：帮我找到关于“房地产信息”关键词的新房楼盘，并查看详细的楼盘图。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[40,148][680,220]</box>,  '房地产信息')\ninput(<ref>请输入楼盘名或地址</ref><box>[30,66][606,126]</box>,  '房地产信息')\nscroll(<box>[0,234][720,1184]</box>,right)<|im_end|>\n<|im_start|>assistant\n"]
            # ['click(<ref>楼盘图</ref><box>[404,450][488,482]</box>)<|im_end|>']
        judgementList = []
        for q, r in zip(decode_query, decode_responses):
            judgmentQuery = q + "\n" + prompt_judgment.format(next_action=r)
            judgementList.append(judgmentQuery)
        image_path = "/mnt/c3-corpus/arm_01/tonghuashun_graph_8110/tonghuashun0_27_196_982_1873/tonghuashun0-screen.png"

        messages = [
            {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                },
                {"type": "text", "text": "<image>" + judgementList[0]},
                # {"type": "text", "text": row['query']},
                ],
            }
        ]

        text = self.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        if self.is_world_process_zero():
            print("**************prepare_reward_inputs********************")
            print(judgementList)  # ["<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>你可以使用的动作为：scroll(<box>[0,0][720,1184]</box>,up)\nscroll(<box>[0,0][720,1184]</box>,down)\nscroll(<box>[0,0][720,1184]</box>,left)\nscroll(<box>[0,0][720,1184]</box>,right)\nscroll(<box>[0,0][720,540]</box>,up)\nscroll(<box>[0,0][720,540]</box>,down)\nscroll(<box>[0,0][720,540]</box>,left)\nscroll(<box>[0,0][720,540]</box>,right)\nclick(<ref>3D沙盘</ref><box>[139,450][227,482]</box>)\nclick(<ref>楼盘讲解</ref><box>[235,450][339,482]</box>)\nclick(<ref>VR</ref><box>[347,450][396,482]</box>)\nclick(<ref>楼盘图</ref><box>[404,450][488,482]</box>)\nclick(<ref>区位图</ref><box>[496,450][580,482]</box>)\nclick(<ref>共90张</ref><box>[606,444][700,488]</box>)\nclick(<ref>1v1全面讲解 边看边聊</ref><box>[222,663][518,701]</box>)\nclick(<ref>立即看房</ref><box>[534,652][678,713]</box>)\nclick(<ref>更多信息</ref><box>[560,791][680,824]</box>)\nclick(<ref>房贷计算</ref><box>[235,948][331,981]</box>)\nclick(<ref>温江-金马 朗河路中铁城阅湖和庭西北侧约130米</ref><box>[120,1068][660,1111]</box>)\nclick(<ref>入围温江热搜楼盘榜第5名</ref><box>[152,1127][660,1170]</box>)\nclick(<ref>「主城西央企水岸大城」</ref><box>[206,738][514,776]</box>)\nclick(<ref>中铁城颐湖题院</ref><box>[30,797][254,840]</box>)\nclick(<ref>在售</ref><box>[266,803][326,835]</box>)\nclick(<ref>住宅</ref><box>[336,803][396,835]</box>)\nclick(<ref>7950元/m²</ref><box>[561,796][690,842]</box>)\nclick(<ref>楼盘地址：温江 - 金马 朗河路中铁城阅湖和庭西北侧约130米</ref><box>[30,883][530,919]</box>)\nclick(<ref>地理位置</ref><box>[550,886][690,919]</box>)\nclick(<ref>开盘时间：2023.9.16</ref><box>[30,935][279,971]</box>)\nclick(<ref>免费咨询：开发商直营，无中间商</ref><box>[30,987][638,1023]</box>)\nclick(<ref>首付14.6万起不限购</ref><box>[72,1039][324,1069]</box>)\nclick(<ref>向上滑动查看更多</ref><box>[264,1111][456,1144]</box>)\nclick(<ref>68</ref><box>[612,66][646,96]</box>)\nclick(<ref>提问</ref><box>[536,936][700,1024]</box>)\nclick(<ref>关注</ref><box>[40,1127][88,1160]</box>)\nclick(<ref>预约看房</ref><box>[146,1127][242,1160]</box>)\nclick(<ref>微聊</ref><box>[342,1077][406,1120]</box>)\nclick(<ref>快速在线咨询</ref><box>[314,1122][434,1150]</box>)\nclick(<ref>致电售楼处</ref><box>[515,1077][675,1120]</box>)\nclick(<ref>了解更多优惠信息</ref><box>[515,1122][675,1150]</box>)\n你需要完成如下任务：帮我找到关于“房地产信息”关键词的新房楼盘，并查看详细的楼盘图。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[40,148][680,220]</box>,  '房地产信息')\ninput(<ref>请输入楼盘名或地址</ref><box>[30,66][606,126]</box>,  '房地产信息')\nscroll(<box>[0,234][720,1184]</box>,right)<|im_end|>\n<|im_start|>assistant\n\n判断：请分析当前状态和已完成的动作，判断下一步动作是否有助于进一步完成任务。下一步动作为\nclick(<ref>楼盘图</ref><box>[404,450][488,482]</box>)<|im_end|>\n最终判断：下一步动作是否有助于完成任务? (yes or no)"]
            print(text)
        reward_inputs = self.tokenizer.encode(text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
        if self.is_world_process_zero():
            print("**************prepare_reward_inputs********************")
            print(reward_inputs.size())

    @torch.no_grad()
    def get_rewards(
        self,
        queries: List["torch.Tensor"],
        responses: List["torch.Tensor"],
    ) -> List["torch.Tensor"]:
        r"""
        Computes scores using given reward model.

        Both inputs and outputs are put on CPU.
        """
        if self.finetuning_args.reward_model_type == "api":
            token_ids = [torch.cat((q, r), dim=-1).tolist() for q, r in zip(queries, responses)]
            messages = self.tokenizer.batch_decode(token_ids, skip_special_tokens=False)
            return get_rewards_from_server(self.reward_model, messages)

        if self.args.output_dir.endswith("ppo_judge"):
            batch: Dict[str, "torch.Tensor"] = self.prepare_model_inputs(queries, responses)
            unwrapped_model: "AutoModelForCausalLMWithValueHead" = self.accelerator.unwrap_model(self.model)
            reward_model = self.reward_model

            reward_batch = self.prepare_reward_inputs(queries, responses)

            with unwrap_model_for_generation(reward_model, self.accelerator), self.amp_context:  # support bf16
                values: "torch.Tensor" = reward_model(**batch, return_dict=True, use_cache=False)[-1]
                reward_logits, reward_loss, reward_value = reward_model(**batch, return_dict=True, use_cache=False)
            rewards = values.gather(dim=-1, index=(batch["attention_mask"].sum(dim=-1, keepdim=True) - 1))

            if self.is_world_process_zero():
                print("*******ppo judge****************")
                print(rewards)  # tensor([[-0.0058]], device='cuda:0', dtype=torch.float16)
                print(values.size())  # torch.Size([1, 2499]) batch*seqlen
                print(batch["attention_mask"].sum(dim=-1, keepdim=True) - 1)  # tensor([[2498]], device='cuda:0')
                batch_size_temp = values.size(dim=1)
                print(batch_size_temp)  # 2499
                text_temp = "yes"
                encoded_text = self.tokenizer.encode(text_temp)
                print(encoded_text)  # [9693]
                text_temp = "no"
                encoded_text = self.tokenizer.encode(text_temp)
                print(encoded_text)  # [2152]
                print(rewards.size())  # torch.Size([1, 1])
                print("**************batch******************")
                # print(batch)#{'input_ids': tensor([[151644,   8948,    198,  ...,    198,  20606, 151645]],device='cuda:0'), 'attention_mask': tensor([[1, 1, 1,  ..., 1, 1, 1]], device='cuda:0')}
                # print(batch["attention_mask"].size())   #torch.Size([1, 1916])
                # print(return_args)#(tensor([[[-4.0273, -4.4961, -5.1523,  ..., -4.8125, -4.8125, -4.8125], device='cuda:0'), None, tensor([[-1.5537, -1.4912, -0.6797,  ..., -0.0421,  2.6855, -0.0433]],device='cuda:0', dtype=torch.float16))

                print(reward_logits.size())  # torch.Size([1, 2581, 152064])
                print(reward_loss)  # None
                print(reward_value.size())  # torch.Size([1, 2581])
                print(batch["attention_mask"].size())  # torch.Size([1, 2581])
                print(batch["input_ids"].size())  # torch.Size([1, 2581])
                print(queries)  # [tensor([151644,   8948,    198,  ..., 151644,  77091,    198])]
                print(responses)  # [tensor([  3678,  22726,   1097,     29, 105582,  28029,    522,   1097,   1784, 2011,  30768,     19,     15,     19,     11,     19,     20,     15, 1457,     19,     23,     23,     11,     19,     23,     17,  30961,2011,   9231, 151645])]
                decode_query = self.tokenizer.batch_decode(queries, skip_special_tokens=True)
                print(decode_query)  # ['system\nYou are a helpful assistant.\nuser\n你可以使用的动作为：click(<ref>nothing</ref><box>[20,48][80,144]</box>)\ninput(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>,)\nclick(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>)\nclick(<ref>地图</ref><box>[536,48][630,144]</box>)\nclick(<ref>nothing</ref><box>[640,48][700,144]</box>)\nclick(<ref>区域</ref><box>[29,168][115,206]</box>)\nclick(<ref>价格</ref><box>[173,168][259,206]</box>)\nclick(<ref>户型</ref><box>[317,168][403,206]</box>)\nclick(<ref>更多</ref><box>[461,168][547,206]</box>)\nclick(<ref>排序</ref><box>[603,168][659,206]</box>)\nscroll(<box>[0,230][720,302]</box>,up)\nscroll(<box>[0,230][720,302]</box>,down)\nscroll(<box>[0,230][720,302]</box>,left)\nscroll(<box>[0,230][720,302]</box>,right)\nclick(<ref>现房</ref><box>[60,230][108,286]</box>)\nclick(<ref>国企开发</ref><box>[168,230][264,286]</box>)\nclick(<ref>积分不限</ref><box>[324,230][420,286]</box>)\nclick(<ref>热门楼盘</ref><box>[480,230][576,286]</box>)\nclick(<ref>日照模拟</ref><box>[636,230][720,286]</box>)\nscroll(<box>[0,302][720,1184]</box>,up)\nscroll(<box>[0,302][720,1184]</box>,down)\nscroll(<box>[0,302][720,1184]</box>,left)\nscroll(<box>[0,302][720,1184]</box>,right)\nclick(<ref>在售</ref><box>[304,323][364,355]</box>)\nclick(<ref>长嘉汇</ref><box>[374,318][680,360]</box>)\nclick(<ref>南岸  南滨路</ref><box>[304,370][424,400]</box>)\nclick(<ref>住宅  96-174㎡</ref><box>[450,370][680,400]</box>)\nclick(<ref>22000元/m²</ref><box>[304,400][471,462]</box>)\nclick(<ref>项目在建</ref><box>[304,462][416,494]</box>)\nclick(<ref>购物中心</ref><box>[426,462][538,494]</box>)\nclick(<ref>商业街</ref><box>[548,462][636,494]</box>)\nclick(<ref>在售</ref><box>[304,579][364,611]</box>)\nclick(<ref>俊峰山万里</ref><box>[374,574][680,616]</box>)\nclick(<ref>沙坪坝  石井坡</ref><box>[304,626][446,656]</box>)\nclick(<ref>别墅  109-125㎡</ref><box>[472,626][680,656]</box>)\nclick(<ref>258万元/套起</ref><box>[304,656][471,718]</box>)\nclick(<ref>现房</ref><box>[304,718][368,750]</box>)\nclick(<ref>一房一价</ref><box>[378,718][490,750]</box>)\nclick(<ref>西区</ref><box>[500,718][564,750]</box>)\nclick(<ref>在售</ref><box>[304,835][364,867]</box>)\nclick(<ref>东亚白云湖</ref><box>[374,830][680,872]</box>)\nclick(<ref>璧山  璧山区</ref><box>[304,882][424,912]</box>)\nclick(<ref>住宅/别墅  92-590㎡</ref><box>[450,882][680,912]</box>)\nclick(<ref>6200元/m²</ref><box>[304,912][450,974]</box>)\nclick(<ref>VR看房</ref><box>[304,974][398,1006]</box>)\nclick(<ref>大型社区</ref><box>[408,974][520,1006]</box>)\nclick(<ref>改善置业</ref><box>[530,974][642,1006]</box>)\nclick(<ref>科学城西湖山匠著</ref><box>[342,1026][534,1054]</box>)\nclick(<ref>在售</ref><box>[304,1129][364,1161]</box>)\nclick(<ref>龙湖長滩原麓</ref><box>[374,1124][680,1166]</box>)\nclick(<ref>两江新区  龙兴</ref><box>[304,1176][446,1184]</box>)\nclick(<ref>住宅/别墅  124-143㎡</ref><box>[472,1176][680,1184]</box>)\n你需要完成如下任务：帮我找到重庆地区的新房楼盘信息，并查看“中海璟里”楼盘的详细信息。\n已完成的动作如下：click(<ref>新房</ref><box>[57,495][109,531]</box>)\nclick(<ref>全部楼盘</ref><box>[36,530][140,560]</box>)\nassistant\n']
                decode_responses = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
                print(decode_responses)  # ["input(<ref>请输入楼盘名或地址</ref><box>[90,66][536,126]</box>,  '房产搜索')"]
                # response_logits= reward_logits.gather(dim=-1, index=(batch["attention_mask"].sum(dim=-1, keepdim=True) - 1))
                # print(response_logits.size())
                # print(response_logits)
            return rewards.float().detach()  # use fp32 type

        batch: Dict[str, "torch.Tensor"] = self.prepare_model_inputs(queries, responses)
        unwrapped_model: "AutoModelForCausalLMWithValueHead" = self.accelerator.unwrap_model(self.model)

        if self.finetuning_args.reward_model_type == "lora":
            replace_model(unwrapped_model, target="reward")
            reward_model = self.model
        else:
            reward_model = self.reward_model

        with unwrap_model_for_generation(reward_model, self.accelerator), self.amp_context:  # support bf16
            values: "torch.Tensor" = reward_model(**batch, return_dict=True, use_cache=False)[-1]

        if self.finetuning_args.reward_model_type == "lora":
            replace_model(unwrapped_model, target="default")

        rewards = values.gather(dim=-1, index=(batch["attention_mask"].sum(dim=-1, keepdim=True) - 1))
        return rewards.float().detach()  # use fp32 type

    @override
    @PPODecorators.empty_device_cache()
    def batched_forward_pass(
        self,
        model: "AutoModelForCausalLMWithValueHead",
        queries: "torch.Tensor",
        responses: "torch.Tensor",
        model_inputs: Dict[str, Any],
        return_logits: bool = False,
        response_masks: Optional["torch.Tensor"] = None,
    ) -> Tuple["torch.Tensor", Optional["torch.Tensor"], "torch.Tensor", "torch.Tensor"]:
        r"""
        Calculates model outputs in multiple batches.

        Subclass and override to inject custom behavior.
        """
        bs = len(queries)
        fbs = self.config.mini_batch_size
        all_logprobs = []
        all_logits = []
        all_masks = []
        all_values = []

        for i in range(math.ceil(bs / fbs)):
            input_kwargs = {key: value[i * fbs: (i + 1) * fbs] for key, value in model_inputs.items()}
            query_batch = queries[i * fbs: (i + 1) * fbs]
            response_batch = responses[i * fbs: (i + 1) * fbs]
            if response_masks is not None:
                response_masks_batch = response_masks[i * fbs: (i + 1) * fbs]
            input_ids = input_kwargs["input_ids"]
            attention_mask = input_kwargs["attention_mask"]

            with self.amp_context:  # support bf16
                logits, _, values = model(**input_kwargs, return_dict=True, use_cache=False)

            logprobs = logprobs_from_logits(logits[:, :-1, :], input_ids[:, 1:])
            masks = torch.zeros_like(attention_mask)
            masks[:, :-1] = attention_mask[:, 1:]

            for j in range(len(query_batch)):
                start = len(query_batch[j]) - 1
                if attention_mask[j, 0] == 0:  # offset left padding
                    start += attention_mask[j, :].nonzero()[0].item()
                end = start + len(response_batch[j])

                if response_masks is not None:
                    response_masks_batch = torch.cat((torch.zeros_like(query_batch[j]), response_masks_batch[j]))[1:]

                masks[j, :start] = 0
                masks[j, end:] = 0
                if response_masks is not None:
                    masks[j, start:end] = masks[j, start:end] * response_masks_batch[j][start:end]

            if return_logits:
                all_logits.append(logits)
            else:
                del logits

            all_values.append(values)
            all_logprobs.append(logprobs)
            all_masks.append(masks)

        return (
            torch.cat(all_logprobs),
            torch.cat(all_logits)[:, :-1] if return_logits else None,
            torch.cat(all_values)[:, :-1],
            torch.cat(all_masks)[:, :-1],
        )

    @override
    def save_model(self, output_dir: Optional[str] = None) -> None:
        r"""
        Saves model checkpoint.

        Subclass and override to inject custom behavior.
        """
        if output_dir is None:
            output_dir = self.args.output_dir

        if self.is_fsdp_enabled or self.is_deepspeed_enabled:
            try:
                state_dict = self.accelerator.get_state_dict(self.model)  # must be called at all ranks
                if self.args.should_save:
                    self._save(output_dir, state_dict=state_dict)
            except ValueError:
                logger.warning(
                    " stage3_gather_16bit_weights_on_model_save=false. Saving the full checkpoint instead,"
                    " use zero_to_fp32.py to recover weights"
                )
                if self.args.should_save:
                    self._save(output_dir, state_dict={})
                # remove the dummy state_dict
                remove_dummy_checkpoint(self.args.should_save, output_dir, [WEIGHTS_NAME, SAFE_WEIGHTS_NAME])
                self.model.save_checkpoint(output_dir)

        elif self.args.should_save:
            unwrapped_model: "AutoModelForCausalLMWithValueHead" = self.accelerator.unwrap_model(self.model)
            self._save(output_dir, state_dict=unwrapped_model.state_dict())
