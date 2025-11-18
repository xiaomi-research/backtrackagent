# Copyright 2024 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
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

from typing import TYPE_CHECKING, List, Optional

from ...data import SFTDataCollatorWith4DAttentionMask, get_dataset, get_template_and_fix_tokenizer, SFTDataCollatorWith4DAttentionMaskWithImg
from ...extras.constants import IGNORE_INDEX
from ...extras.misc import get_logits_processor
from ...extras.ploting import plot_loss
from ...model import load_model, load_tokenizer
from ..trainer_utils import create_modelcard_and_push
from .metric import ComputeAccuracy, ComputeSimilarity, eval_logit_processor
from .trainer import CustomSeq2SeqTrainer
from .trainer_0124_backtrack import CustomSeq2SeqTrainerBacktrack
from .trainer_0124_judge import CustomSeq2SeqTrainerJudge
from .trainer_0208_judge import CustomSeq2SeqTrainerJudgeReflector2Img
from .trainer_0206_judge import CustomSeq2SeqTrainerSmallJudge
from .trainer_0124_reach import CustomSeq2SeqTrainerReach
from .trainer_backtrack_judge import CustomSeq2SeqTrainerBacktrackJudge
from transformers import Qwen2VLForConditionalGeneration
import torch

from accelerate import Accelerator
# CustomSeq2SeqLossTrainer


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


def run_sft(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[List["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    if getattr(model, "is_quantized", False) and not training_args.do_train:
        setattr(model, "_hf_peft_config_loaded", True)  # hack here: make model compatible with prediction

    # Override the decoding parameters of Seq2SeqTrainer
    training_args.generation_max_length = training_args.generation_max_length or data_args.cutoff_len
    training_args.generation_num_beams = data_args.eval_num_beams or training_args.generation_num_beams
    training_args.remove_unused_columns = False  # important for multimodal dataset

    # Metric utils
    metric_module = {}
    if training_args.predict_with_generate:
        metric_module["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
    elif finetuning_args.compute_accuracy:
        metric_module["compute_metrics"] = ComputeAccuracy()
        metric_module["preprocess_logits_for_metrics"] = eval_logit_processor

    # Initialize our Trainer

    if "just_backtrack" in training_args.output_dir:
        data_collator = SFTDataCollatorWith4DAttentionMaskWithImg(
            template=template,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )
        # target=self.tokenizer.batch_decode(input["labels"])

        trainer = CustomSeq2SeqTrainerBacktrack(
            model=model,
            args=training_args,
            finetuning_args=finetuning_args,
            data_collator=data_collator,
            callbacks=callbacks,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )
    elif "just_judge" in training_args.output_dir:
        data_collator = SFTDataCollatorWith4DAttentionMaskWithImg(
            template=template,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )
        # target=self.tokenizer.batch_decode(input["labels"])
        # zero2_plugin = DeepSpeedPlugin(hf_ds_config="/wqz/mnt/wuqinzhuo/Backtrack/LLaMA-Factory/examples/deepspeed/ds_z2_offload_config_0129.json")
        # zero3_plugin = DeepSpeedPlugin(hf_ds_config="/wqz/mnt/wuqinzhuo/Backtrack/LLaMA-Factory/examples/deepspeed/ds_z3_config_0129.json")

        # accelerator = Accelerator(deepspeed_plugin=zero3_plugin)

        judge_model_dir = "/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0106_1224_judge_all_e5/checkpoint-45980"
        # judge_model_dir= "/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_ActionSpace_size2408_minlei_e2/checkpoint-8116"
        print("model_args")
        print(model_args)
        # judge_model_args=model_args
        # judge_model_args.model_name_or_path=judge_model_dir
        # print("judge_model_args")
        # print(judge_model_args)
        # judge_model = load_model(tokenizer, judge_model_args, finetuning_args, is_trainable=False)
        # if getattr(judge_model, "is_quantized", False) :
        #    setattr(judge_model, "_hf_peft_config_loaded", True)  # hack here: make model compatible with prediction
        judge_model = Qwen2VLForConditionalGeneration.from_pretrained(judge_model_dir,
            torch_dtype=torch.bfloat16, local_files_only=True)  # trust_remote_code=True,cache_dir=model_args.cache_dir,revision=model_args.model_revision,token=model_args.hf_hub_token)#, device_map="auto"
        # judge_optimizer=torch.optim.Adam(judge_model.parameters(), lr=1e-5, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)
        # judge_model = accelerator.prepare(judge_model)
        # judge_model.eval()

        # judge_model.cuda()
        # judge_model= Accelerator().prepare(judge_model)
        # judge_model.eval()
        print("judge_model.cuda()")
        #
        # judge_model = Qwen2VLForConditionalGeneration.from_pretrained(
        #    judge_model_dir,  torch_dtype=torch.bfloat16,attn_implementation="flash_attention_2", )#, device_map="auto"

        trainer = CustomSeq2SeqTrainerJudge(
            model=model,
            judge_model=judge_model,
            args=training_args,
            finetuning_args=finetuning_args,
            data_collator=data_collator,
            callbacks=callbacks,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )
    elif "just_smalljudge" in training_args.output_dir:
        data_collator = SFTDataCollatorWith4DAttentionMaskWithImg(
            template=template,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )

        judge_model_dir = "/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0106_1224_judge_all_e5/checkpoint-45980"
        print("model_args")
        print(model_args)
        # judge_model = Qwen2VLForConditionalGeneration.from_pretrained(judge_model_dir,  \
        #    torch_dtype=torch.bfloat16,local_files_only=True)# trust_remote_code=True,cache_dir=model_args.cache_dir,revision=model_args.model_revision,token=model_args.hf_hub_token)#, device_map="auto"

        trainer = CustomSeq2SeqTrainerSmallJudge(
            model=model,
            args=training_args,
            finetuning_args=finetuning_args,
            data_collator=data_collator,
            callbacks=callbacks,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )
    elif "just_reach" in training_args.output_dir:
        print("####################CustomSeq2SeqTrainerReach########################")
        data_collator = SFTDataCollatorWith4DAttentionMaskWithImg(
            template=template,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )
        trainer = CustomSeq2SeqTrainerReach(
            model=model,
            args=training_args,
            finetuning_args=finetuning_args,
            data_collator=data_collator,
            callbacks=callbacks,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )
    elif "backtrack_judge" in training_args.output_dir:
        print("####################CustomSeq2SeqTrainerBacktrackJudge########################")
        data_collator = SFTDataCollatorWith4DAttentionMaskWithImg(
            template=template,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )

        trainer = CustomSeq2SeqTrainerBacktrackJudge(
            model=model,
            args=training_args,
            finetuning_args=finetuning_args,
            data_collator=data_collator,
            callbacks=callbacks,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )
    elif "just_reflector_judge" in training_args.output_dir:
        print("####################CustomSeq2SeqTrainerBacktrackJudge########################")
        data_collator = SFTDataCollatorWith4DAttentionMaskWithImg(
            template=template,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )

        judge_model_dir = "/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_0106_1224_judge_all_e5/checkpoint-45980"
        # judge_model_dir= "/wqz/mnt/wuqinzhuo/Backtrack/ckpt/qwen2_1224_ActionSpace_size2408_minlei_e2/checkpoint-8116"
        print("model_args")
        print(model_args)

        judge_model = Qwen2VLForConditionalGeneration.from_pretrained(judge_model_dir,
            torch_dtype=torch.bfloat16, local_files_only=True)  # trust_remote_code=True,cache_dir=model_args.cache_dir,revision=model_args.model_revision,token=model_args.hf_hub_token)#, device_map="auto"

        trainer = CustomSeq2SeqTrainerJudgeReflector2Img(
            model=model,
            args=training_args,
            finetuning_args=finetuning_args,
            data_collator=data_collator,
            callbacks=callbacks,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )
    else:
        print("################CustomSeq2SeqTrainer#############################")
        data_collator = SFTDataCollatorWith4DAttentionMask(
            template=template,
            pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
            label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn,
            attn_implementation=getattr(model.config, "_attn_implementation", None),
            compute_dtype=model_args.compute_dtype,
            **tokenizer_module,
        )

        trainer = CustomSeq2SeqTrainer(
            model=model,
            args=training_args,
            finetuning_args=finetuning_args,
            data_collator=data_collator,
            callbacks=callbacks,
            **dataset_module,
            **tokenizer_module,
            **metric_module,
        )
    # Keyword arguments for `model.generate`
    gen_kwargs = generating_args.to_dict()
    gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    gen_kwargs["logits_processor"] = get_logits_processor()

    # Training
    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
        if trainer.is_world_process_zero() and finetuning_args.plot_loss:
            plot_loss(training_args.output_dir, keys=["loss", "eval_loss", "eval_accuracy"])

    if training_args.predict_with_generate:
        tokenizer.padding_side = "left"  # use left-padding in generation

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate(metric_key_prefix="eval", **gen_kwargs)
        if training_args.predict_with_generate:  # eval_loss will be wrong if predict_with_generate is enabled
            metrics.pop("eval_loss", None)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # Predict
    if training_args.do_predict:
        predict_results = trainer.predict(dataset_module["eval_dataset"], metric_key_prefix="predict", **gen_kwargs)
        if training_args.predict_with_generate:  # predict_loss will be wrong if predict_with_generate is enabled
            predict_results.metrics.pop("predict_loss", None)
        trainer.log_metrics("predict", predict_results.metrics)
        trainer.save_metrics("predict", predict_results.metrics)
        trainer.save_predictions(dataset_module["eval_dataset"], predict_results)

    # Create model card
    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)
