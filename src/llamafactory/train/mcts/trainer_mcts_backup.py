from __future__ import annotations

from typing import Any

import random
import torch
from torch.nn.utils.rnn import pad_sequence
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from mcts_rl.datasets import (
    PromptOnlyBatch, PromptOnlyPostBatch,
)
from mcts_rl.trainers import TSRLTrainer
from mcts_rl.utils import (
    gather_log_probabilities,
    get_all_reduce_max,
    get_all_reduce_mean,
    math_equal,
    extract_answer,
    csr_equal,
    calculate_preference_confidence,
    get_final_qa_index,
    pad_tensors,
)
from mcts_rl.configs.constants import PROMPT_ASSISTANT, PROMPT_BEGIN
from mcts_rl.algorithms.mcts.mcts import (
    StepLMWorldModel,
    StepLMConfig,
    SearchArgs,
    MCTS,
    MCTSNode,
    MCTSConfig,
    TreeConstructor,
)


class TreeConstructor(ABC, Generic[State, Action, Example]):
    def __init__(self,
                 world_model: WorldModel[State, Action, Example],
                 search_config: SearchConfig[State, Action, Example],
                 search_algo: SearchAlgorithm) -> None:
        self.world_model = world_model
        self.search_config = search_config
        self.search_algo = search_algo

    def __call__(self, example: Example, node=None, **kwargs) -> HasTerminalStateAndTrace[State]:
        self.world_model.update_example(example)
        self.search_config.update_example(example)
        return self.search_algo(self.world_model,
                                self.search_config,
                                root_node=node,
                                **kwargs)


class MCTSTrainer(TSRLTrainer):
    TRAINING_TYPE = 'mcts'

    def init_mcts_searcher(self) -> None:
        world_model = StepLMWorldModel(
            max_length=self.generation_config.max_length,
            base_tokenizer=self.tokenizer,
            generation_config=self.generation_config,
        )
        search_cfg = StepLMConfig(SearchArgs(
            ref_policy_model=self.actor_reference_model,
            base_tokenizer=self.tokenizer,
            generation_config=self.generation_config,
            n_actions=self.args.n_actions,
            n_init_actions=self.args.n_init_actions,
            breadth_limit=self.args.breadth_limit,
            depth_limit=self.args.depth_limit,
            force_terminating_on_depth_limit=self.args.force_terminating_on_depth_limit,
            kl_coeff=self.args.kl_coeff,
            disable_tqdm=False,
            no_self_eval=self.args.no_self_eval,
            reward_model=self.reward_model if self.use_reward_model else None,
            reward_tokenizer=self.reward_tokenizer if self.use_reward_model else None,
            use_code=self.args.use_code,
            use_mcq=self.args.use_mcq,
            eval_mode=self.args.eval_mode,
            temperature=self.args.temperature,
            init_temperature=self.args.init_temperature,
            get_tp_zero=self.args.get_tp_zero,
            model_type=self.args.model_type,
            include_gt=(not self.args.not_include_gt),
            verbose=self.args.verbose,
        ))
        mcts_algo = MCTS(MCTSConfig(
            w_exp=self.args.w_exp,
            depth_limit=self.args.depth_limit,
            breadth_limit=self.args.breadth_limit,
            n_iters=self.args.n_iters,
            temperature=self.args.mcts_temperature,
            temperature_decay_ratio=self.args.mcts_temperature_decay_ratio,
            consider_diversity=(not self.args.no_consider_diversity),
            length_penalty=self.args.mcts_length_penalty,
        ))
        self.mcts_searcher = TreeConstructor(
            world_model=world_model,
            search_config=search_cfg,
            search_algo=mcts_algo,
        )

    def tree_constructor(self, prompt_only_batch: PromptOnlyBatch | PromptOnlyPostBatch) -> list[dict[str, Any]]:
        """Rollout a batch of experiences."""
        input_ids = prompt_only_batch['input_ids']
        attention_mask = prompt_only_batch['attention_mask']
        answer = prompt_only_batch['answer']  # 26
        assert input_ids.size(0) == 1, '''Only support one instance per device.'''
        seq, attn_msk = input_ids[0], attention_mask[0]
        gt_answer, solution = answer[0], prompt_only_batch['reasoning'][0]  # 9 * 2 = $<<9*2=18>>18  13 * 2 = $<<13*2=26>>26

        if solution.strip():
            self.mcts_searcher.search_config.generation_config.max_new_tokens = min(
                self.args.max_new_tokens,
                max(self.generation_config.max_new_tokens // 4,
                    len(self.tokenizer.encode(solution)) // max(1, self.args.depth_limit - 1))
            )

        self.mcts_searcher.search_config.use_code = ('\nprint(' in solution)
        if self.mcts_searcher.search_algo.policy_model is None or self.global_step % self.args.iteration_interval == 0:
            self.mcts_searcher.search_algo.policy_model = self.actor_reference_model if self.args.offline else self.actor_model
        target_probs, Q_values, r_values, base_values, visit_counts, select_indexes = [], [], [], [], [], []
        cur_node = None
        while cur_node is None or not cur_node.is_terminal:
            if cur_node is not None and (self.tokenizer.eos_token_id in cur_node.action or self.tokenizer.convert_tokens_to_ids("<|eot_id|>") in cur_node.action):
                cur_node.is_terminal = True
                break
            # MCTS for next step
            mcts_rst = self.mcts_searcher({
                'input_ids': seq, 'attention_mask': attn_msk,
                'answer': gt_answer, 'reasoning': solution,
                'answer_content': prompt_only_batch['answer_content'][0],
            }, node=cur_node)
            pi, cur_node = mcts_rst.next_action_pi, mcts_rst.tree_state
            target_probs.append(pi)
            Q_values.append([child.Q for child in cur_node.children])
            r_values.append([child.r for child in cur_node.children])
            base_values.append([child.value for child in cur_node.children])
            visit_counts.append([child.N for child in cur_node.children])

            cur_node = cur_node.children[mcts_rst.next_action_idx]
            select_indexes.append(mcts_rst.next_action_idx)

            if self.args.n_actions == 1:
                break

        dist.barrier()

        return [
            self.post_tree_construct(
                prompt=input_ids[idx],
                target_probs=target_probs,
                Q_values=Q_values,
                r_values=r_values,
                base_values=base_values,
                visit_counts=visit_counts,
                select_indexes=select_indexes,
                cur_node=mcts_rst.tree_state,
                solution=(solution, gt_answer,),
                cur_max_new_tokens=self.mcts_searcher.search_config.generation_config.max_new_tokens,
            )
            for idx in range(input_ids.size(0))
        ]

    def post_tree_construct(
        self,
        prompt: torch.Tensor,
        target_probs: list[torch.Tensor],
        Q_values: list[list[float]],
        r_values: list[list[float]],
        base_values: list[list[float]],
        visit_counts: list[list[int]],
        select_indexes: list[int],
        cur_node: MCTSNode,
        solution: tuple = None,
        cur_max_new_tokens: int = 32,
    ) -> dict[str, Any]:
        exec(f'''import pickle\nwith open('{self.args.output_dir}/mcts_rst.pkl', 'wb') as f: \n    pickle.dump(cur_node, f)''')

        while cur_node.depth:
            cur_node = cur_node.parent

        prompts, candidates, init_value_list, step_id = [], [], [], 0
        while cur_node.children:
            next_completions = []
            for child in cur_node.children:
                cur_child = child
                next_completion = [cur_child.action]
                while cur_child.children and len(cur_child.children) == 1:  # no other candidate(s)
                    cur_child = cur_child.children[0]
                    next_completion.append(cur_child.action)
                next_completions.append(torch.cat(next_completion, dim=-1))

            # record the scores: \pi (visiting count), Q values, advantages (relative values), base/init (absolute) values
            scores = [(q, s, r, bv, vc) for s, q, r, bv, vc in zip(target_probs[step_id], Q_values[step_id], r_values[step_id], base_values[step_id], visit_counts[step_id])]
            _candidates = [[x[1], scores[x[0]]] for x in sorted(enumerate(next_completions), key=lambda x: scores[x[0]])]
            init_values = [x[1][-1] for x in _candidates]  # using visit count
            _candidates = [x[0] for x in _candidates]
            prompts.append(prompt)
            candidates.append(_candidates)
            init_value_list.append(init_values)

            cur_node = cur_node.children[select_indexes[step_id]]
            prompt = torch.cat([prompt, cur_node.action], dim=-1)
            step_id += 1
            while cur_node.children and len(cur_node.children) == 1:  # no other candidate(s)
                cur_node = cur_node.children[0]
                prompt = torch.cat([prompt, cur_node.action], dim=-1)
                step_id += 1

        mini_batches = {k: [] for k in ['prompts_list', 'input_ids_list', 'attention_mask_list', 'init_value_list']}
        for prompt, next_completions, init_values in zip(prompts, candidates, init_value_list):
            prompt = torch.stack([prompt for _ in next_completions], dim=0)
            attention_mask = pad_sequence([
                torch.ones((prompt.size(-1) + x.size(-1),), dtype=torch.bool, device=prompt.device)
                for x in next_completions
            ], batch_first=True, padding_value=False)
            next_completions = pad_sequence(next_completions, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            input_ids = torch.cat((prompt, next_completions), dim=-1)
            if input_ids.size(-1) > self.generation_config.max_length:
                continue
            mini_batches['prompts_list'].append(prompt)
            mini_batches['input_ids_list'].append(input_ids)
            mini_batches['attention_mask_list'].append(attention_mask)
            mini_batches['init_value_list'].append(init_values)

        if self.args.few_shot and self.args.model_type == 'gpt-j':
            qa_idx = get_final_qa_index(mini_batches['prompts_list'][0][0])
            mini_batches['prompts_list'] = [x[:, qa_idx:] for x in mini_batches['prompts_list']]
            mini_batches['input_ids_list'] = [x[:, qa_idx:] for x in mini_batches['input_ids_list']]
            mini_batches['attention_mask_list'] = [x[:, qa_idx:] for x in mini_batches['attention_mask_list']]

        r = max(r_values[-1])
        is_correct = False
        if len(mini_batches['input_ids_list']):
            text = self.tokenizer.decode(input_ids[-1], skip_special_tokens=True)
            if not text.startswith(PROMPT_BEGIN):
                prediction = text.split(PROMPT_ASSISTANT)[-1]
                if self.mcts_searcher.search_config.use_code:
                    is_correct = math_equal(extract_answer(prediction, use_code=self.mcts_searcher.search_config.use_code), solution[1])
                elif not solution[0].strip():
                    is_correct = csr_equal(prediction, ('(' + solution[1].strip() + ')', ''))
                else:
                    is_correct = math_equal(extract_answer(prediction), extract_answer(f'{solution[0]}\nThe answer is {solution[1]}'))

        mini_batches['prediction'] = (r, is_correct,)
        mini_batches['cur_max_new_tokens'] = cur_max_new_tokens
        return mini_batches

    @staticmethod
    def compute_log_probs(
        model: AutoModelForCausalLM,
        input_ids: torch.LongTensor,
        attention_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        """Compute log probabilities of given sequences."""
        logits = model(input_ids, attention_mask=attention_mask).logits
        return gather_log_probabilities(logits[:, :-1], input_ids[:, 1:])

    def tsrl_step(
        self,
        prompts_list: list[torch.Tensor],
        input_ids_list: list[torch.Tensor],
        attention_mask_list: list[torch.Tensor],
        prediction: tuple = None,
        init_value_list: list[float] = None,
        max_n_sample: int = 8,
        cur_max_new_tokens: int = 32,
    ) -> dict[str, Any]:
        losses, better_sample_rewards, worse_sample_rewards, max_lengths = [], [], [], []
        n_sample = len(input_ids_list)  # B
        start = prompts_list[0].size(-1) - 1  # (B*S), S,  id=S-1
        better_idx = -1  # -1
        worse_idx = 0 if self.args.choose_worst else -2  # -2

        all_better_input_ids, all_worse_input_ids = [], []
        all_better_attention_mask, all_worse_attention_mask = [], []
        all_init_value_list = []
        for sample_id in range(n_sample):
            if len(all_better_input_ids) >= max_n_sample:
                break  # 8

            input_ids = input_ids_list[sample_id]  # B*S, i
            attention_mask = attention_mask_list[sample_id]  # B*S*S, i

            n_output = input_ids.size(0)  # B
            if n_output < 2:
                continue

            if self.args.choose_random:
                worse_idx = random.choice(range(n_output - 1))

            all_better_input_ids.append(input_ids[better_idx])  # -1
            all_worse_input_ids.append(input_ids[worse_idx])  # -2
            all_better_attention_mask.append(attention_mask[better_idx])
            all_worse_attention_mask.append(attention_mask[worse_idx])
            all_init_value_list.extend([init_value_list[sample_id][better_idx], init_value_list[sample_id][worse_idx]])
        all_input_ids = pad_tensors(all_better_input_ids + all_worse_input_ids, pad_value=self.tokenizer.pad_token_id)
        all_attention_mask = pad_tensors(all_better_attention_mask + all_worse_attention_mask, pad_value=False)

        torch.cuda.empty_cache()
        all_sequence_log_probs = self.compute_log_probs(
            self.actor_model.module,
            input_ids=all_input_ids,
            attention_mask=all_attention_mask,
        )  # loss
        all_better_input_ids, all_worse_input_ids = all_input_ids.chunk(chunks=2, dim=0)
        all_better_attention_mask, all_worse_attention_mask = all_attention_mask.chunk(chunks=2, dim=0)  # 2*B
        all_better_sequence_log_probs, all_worse_sequence_log_probs = all_sequence_log_probs.chunk(chunks=2, dim=0)

        label_smoothing_values = []
        for sample_id in range(len(all_better_input_ids)):
            better_input_ids = all_better_input_ids[sample_id]
            better_attention_mask = all_better_attention_mask[sample_id]

            worse_input_ids = all_worse_input_ids[sample_id]
            worse_attention_mask = all_worse_attention_mask[sample_id]

            init_values = [all_init_value_list[sample_id * 2], all_init_value_list[sample_id * 2 + 1]]
            better_sequence_log_probs, worse_sequence_log_probs = all_better_sequence_log_probs[sample_id], all_worse_sequence_log_probs[sample_id]

            with torch.no_grad():
                torch.cuda.empty_cache()
                ref_better_sequence_log_probs = self.compute_log_probs(
                    self.actor_reference_model.module,
                    input_ids=better_input_ids.unsqueeze(0),
                    attention_mask=better_attention_mask.unsqueeze(0),
                )[0]
                torch.cuda.empty_cache()
                ref_worse_sequence_log_probs = self.compute_log_probs(
                    self.actor_reference_model.module,
                    input_ids=worse_input_ids.unsqueeze(0),
                    attention_mask=worse_attention_mask.unsqueeze(0),
                )[0]

            better_end_index = better_attention_mask.nonzero()[-1]
            worse_end_index = worse_attention_mask.nonzero()[-1]
            try:
                diverge_index = (better_input_ids != worse_input_ids).nonzero()[0]
                assert 0 <= diverge_index <= better_end_index, 'diverge index is out of range!'
                assert 0 <= diverge_index <= worse_end_index, 'diverge index is out of range!'
            except BaseException:
                continue

            better_seq_slice = slice(diverge_index - 1, better_end_index)
            worse_seq_slice = slice(diverge_index - 1, worse_end_index)

            better_log_probs = better_sequence_log_probs[better_seq_slice].sum(dim=-1)
            worse_log_probs = worse_sequence_log_probs[worse_seq_slice].sum(dim=-1)
            ref_better_log_probs = ref_better_sequence_log_probs[better_seq_slice].sum(dim=-1)
            ref_worse_log_probs = ref_worse_sequence_log_probs[worse_seq_slice].sum(dim=-1)
            better_log_ratio = better_log_probs - ref_better_log_probs
            worse_log_ratio = worse_log_probs - ref_worse_log_probs
            if self.args.norm_prob or self.args.ipo:
                better_log_ratio /= better_attention_mask[better_seq_slice].sum(dim=-1) ** self.args.length_penalty
                worse_log_ratio /= worse_attention_mask[worse_seq_slice].sum(dim=-1) ** self.args.length_penalty
            logits = better_log_ratio - worse_log_ratio

            if self.args.ipo:
                losses.append((logits - 1 / (2 * self.scale_coeff)) ** 2)
            elif self.args.conservative:
                qb, qw = init_values
                confidence = calculate_preference_confidence(qb, qw)
                label_smoothing = min(1 - confidence, 0.5)
                losses.append(
                    - F.logsigmoid(self.scale_coeff * logits) * (1 - label_smoothing)
                    - F.logsigmoid(-self.scale_coeff * logits) * label_smoothing
                )
                label_smoothing_values.append(label_smoothing)
            else:
                losses.append(-F.logsigmoid(self.scale_coeff * logits))
            better_sample_rewards.append(self.scale_coeff * better_log_ratio.detach())
            worse_sample_rewards.append(self.scale_coeff * worse_log_ratio.detach())

            max_lengths.append(better_attention_mask[start:].float().sum())
            max_lengths.append(worse_attention_mask[start:].float().sum())

        if not len(losses):
            return {}

        loss = torch.stack(losses).mean()
        max_generated_length = torch.stack(max_lengths).max()
        total_max_generated_length = max_generated_length + start
        better_sample_rewards = torch.stack(better_sample_rewards)  # size = (B,)
        worse_sample_rewards = torch.stack(worse_sample_rewards)  # size = (B,)
        rewards_accuracy = (
            (better_sample_rewards > worse_sample_rewards).float().mean()
        )  # size = ()
        better_sample_rewards = better_sample_rewards.mean()  # size = ()
        worse_sample_rewards = worse_sample_rewards.mean()  # size = ()
        rewards = better_sample_rewards + worse_sample_rewards  # size = ()
        rewards_margin = better_sample_rewards - worse_sample_rewards  # size = ()

        torch.cuda.empty_cache()
        self.actor_model.backward(loss)
        self.actor_model.step()

        loss = get_all_reduce_mean(loss)
        rewards = get_all_reduce_mean(rewards)
        better_sample_rewards = get_all_reduce_mean(better_sample_rewards)
        worse_sample_rewards = get_all_reduce_mean(worse_sample_rewards)
        rewards_accuracy = get_all_reduce_mean(rewards_accuracy)
        rewards_margin = get_all_reduce_mean(rewards_margin)
        max_generated_length = get_all_reduce_max(max_generated_length)
        total_max_generated_length = get_all_reduce_max(total_max_generated_length)

        return {
            'train/loss': loss.item(),
            'train/rewards': rewards.item(),
            'train/better_sample_rewards': better_sample_rewards.item(),
            'train/worse_sample_rewards': worse_sample_rewards.item(),
            'train/rewards_accuracy': rewards_accuracy.item(),
            'train/rewards_margin': rewards_margin.item(),
            'train/lr': self.actor_model.optimizer.param_groups[0]['lr'],
            'train/r_scores': float(prediction[0]),
            'train/correct': float(prediction[1]),
            'train/n_sample': n_sample,
            'train/max_generated_length': max_generated_length.item(),
            'train/total_max_generated_length': total_max_generated_length.item(),
            'train/label_smoothing': sum(label_smoothing_values) / len(label_smoothing_values) if len(label_smoothing_values) else 0,
            'train/cur_max_new_tokens': cur_max_new_tokens,
        }


class TSRLTrainer(TrainerBase):  # pylint: disable=too-many-instance-attributes
    """Trainer base class for Tree Search RL training.

    Abstract methods:
        rollout: Rollout a batch of experiences.
        rl_step: Perform a single update step with RL loss.
        eval_step: Perform a single evaluation step.
    """

    TRAINING_TYPE: ClassVar[str] = 'tsrl'

    actor_model: deepspeed.DeepSpeedEngine
    actor_reference_model: deepspeed.DeepSpeedEngine

    ds_train_config: dict[str, Any]
    ds_eval_config: dict[str, Any]

    def __init__(
        self,
        args: argparse.Namespace,
        ds_train_config: dict[str, Any],
        ds_eval_config: dict[str, Any],
    ) -> None:
        """Initialize trainer."""
        self.args = args
        self.ds_train_config = ds_train_config
        self.ds_eval_config = ds_eval_config
        self.global_step = 0

        self.init_models()
        dist.barrier()
        self.init_datasets()
        dist.barrier()
        self.init_engines()
        dist.barrier()

        self.generation_config = GenerationConfig(
            max_length=self.args.max_length,
            max_new_tokens=self.args.max_new_tokens,
            num_return_sequences=self.args.num_return_sequences,
            temperature=self.args.temperature,
            top_p=self.args.top_p,
            repetition_penalty=self.args.repetition_penalty,
            do_sample=True,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        self.init_mcts_searcher()
        dist.barrier()
        self.init_logger()

        # Those value can be changed
        self.kl_coeff = self.args.kl_coeff
        self.clip_range_ratio = self.args.clip_range_ratio
        self.clip_range_score = self.args.clip_range_score
        self.clip_range_value = self.args.clip_range_value
        self.ptx_coeff = self.args.ptx_coeff
        self.gamma = 1.0
        self.gae_lambda = 0.95
        self.scale_coeff = self.args.scale_coeff

    def init_models(self) -> None:
        """Initialize model and tokenizer."""
        if (
            self.ds_train_config is not None
            and self.ds_train_config['zero_optimization']['stage'] == 3
        ):
            self.dstchf_train = HfDeepSpeedConfig(self.ds_train_config)

        if (
            self.ds_eval_config is not None
            and self.ds_eval_config['zero_optimization']['stage'] == 3
        ):
            self.dsechf_eval = HfDeepSpeedConfig(self.ds_eval_config)

        self.actor_model, self.tokenizer = load_pretrained_models(
            self.args.actor_model_name_or_path,
            model_max_length=self.args.max_length,
            padding_side='left',
            auto_model_type=AutoModelForCausalLM,
            trust_remote_code=self.args.trust_remote_code,
        )

        # judge_model = Qwen2VLForConditionalGeneration.from_pretrained(
        #     args.judge_model , torch_dtype="auto", device_map="auto"
        # )
        self.actor_reference_model, _ = load_pretrained_models(
            self.args.actor_ref_model_name_or_path,
            model_max_length=self.args.max_length,
            padding_side='left',
            auto_model_type=AutoModelForCausalLM,
            trust_remote_code=self.args.trust_remote_code,
        )

        self.use_reward_model = False
        if self.args.reward_model_name_or_path:
            self.use_reward_model = True
            self.reward_model, self.reward_tokenizer = load_pretrained_models(
                self.args.reward_model_name_or_path,
                model_max_length=self.args.max_length,
                auto_model_type=AutoModelForScore,
                padding_side='right',
                trust_remote_code=self.args.trust_remote_code,
                auto_model_kwargs={
                    'score_type': 'reward',
                    'do_normalize': self.args.normalize_reward,
                },
            )
            self.reward_model.set_normalize(self.args.normalize_reward)

    def init_datasets(self) -> None:
        """Initialize training and evaluation datasets."""
        if (
            self.args.per_device_prompt_batch_size
            * self.args.num_return_sequences
            % self.args.per_device_train_batch_size
            != 0
        ):
            raise ValueError(
                'The number of prompt-only samples must be divisible by the micro batch size.',
            )

        prompt_only_dataset = PromptOnlyDataset(
            self.args.train_datasets,
            tokenizer=self.tokenizer,
            use_mcq=self.args.use_mcq,
            few_shot=self.args.few_shot,
            model_type=self.args.model_type,
        ) if not self.args.post else PromptOnlyPostDataset(
            self.args.train_datasets,
            tokenizer=self.tokenizer,
        )

        if self.args.need_eval:
            if self.args.eval_datasets is None and self.args.eval_split_ratio is not None:
                prompt_only_dataset, eval_dataset = prompt_only_dataset.split_train_test(
                    split_ratio=self.args.eval_split_ratio,
                )
                self.eval_dataloader = DataLoader(
                    eval_dataset,
                    collate_fn=eval_dataset.get_collator(),
                    sampler=DistributedSampler(eval_dataset, shuffle=True),
                    batch_size=self.args.per_device_eval_batch_size,
                )
            elif self.args.eval_datasets is not None and self.args.eval_split_ratio is None:
                eval_dataset = PromptOnlyDataset(
                    self.args.eval_datasets,
                    tokenizer=self.tokenizer,
                    use_mcq=self.args.use_mcq,
                    few_shot=self.args.few_shot,
                    model_type=self.args.model_type,
                )
                self.eval_dataloader = DataLoader(
                    eval_dataset,
                    collate_fn=eval_dataset.get_collator(),
                    sampler=DistributedSampler(eval_dataset, shuffle=True),
                    batch_size=self.args.per_device_eval_batch_size,
                )
            else:
                raise ValueError('Either `eval_datasets` or `eval_split_ratio` should be provided.')
        else:
            self.eval_dataloader = None

        self.prompt_only_dataloader = DataLoader(
            prompt_only_dataset,
            collate_fn=prompt_only_dataset.get_collator(),
            sampler=DistributedSampler(prompt_only_dataset, shuffle=True),
            batch_size=self.args.per_device_prompt_batch_size,
        )

        self.use_ptx = self.args.ptx_datasets is not None
        if self.use_ptx:
            ptx_dataset = SupervisedDataset(
                self.args.ptx_datasets,
                tokenizer=self.tokenizer,
            )

            self.ptx_dataloader = DataLoader(
                ptx_dataset,
                collate_fn=ptx_dataset.get_collator(),
                sampler=DistributedSampler(ptx_dataset, shuffle=True),
                batch_size=self.args.per_device_ptx_batch_size,
            )
        else:
            self.ptx_dataloader = DataLoader(DummyDataset(len(self.prompt_only_dataloader)))

        self.args.total_training_steps = int(
            len(self.prompt_only_dataloader)
            * self.args.epochs
            * self.args.update_iters
            * self.args.per_device_prompt_batch_size
            * self.args.num_return_sequences
            // self.args.per_device_train_batch_size,
        )

    def _init_train_engine(
        self,
        model: nn.Module,
        weight_decay: float,
        lr: float,
        lr_scheduler_type: str,
        lr_warmup_ratio: float,
        total_training_steps: int,
        ds_config: dict[str, Any],
    ) -> deepspeed.DeepSpeedEngine:
        optimizer_grouped_parameters = get_optimizer_grouped_parameters(model, weight_decay)
        if (
            ds_config['zero_optimization'].get('offload_optimizer', {}).get('device', 'none')
            != 'none'
        ):
            optimizer = DeepSpeedCPUAdam(optimizer_grouped_parameters, lr=lr, betas=ADAM_BETAS)
        else:
            optimizer = FusedAdam(optimizer_grouped_parameters, lr=lr, betas=ADAM_BETAS)

        lr_scheduler_update_steps = total_training_steps // ds_config['gradient_accumulation_steps']
        num_warmup_steps = int(lr_scheduler_update_steps * lr_warmup_ratio)
        lr_scheduler = get_scheduler(
            name=lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=lr_scheduler_update_steps,
        )
        engine, *_ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            config=ds_config,
        )
        if self.args.resume_from_ckpt is not None:
            deepspeed_load_checkpoint(engine, self.args.resume_from_ckpt)
        return engine

    def _init_eval_engine(
        self,
        model: nn.Module,
        ds_config: dict[str, Any],
    ) -> deepspeed.DeepSpeedEngine:
        engine, *_ = deepspeed.initialize(
            model=model,
            config=ds_config,
        )
        return engine

    def init_engines(self) -> None:
        """Initialize DeepSpeed engines."""
        actor_ds_config = copy.deepcopy(self.ds_train_config)
        actor_total_training_steps = self.args.total_training_steps
        if self.use_ptx:
            self.args.gradient_accumulation_steps *= 2
            actor_ds_config['train_batch_size'] *= 2
            actor_ds_config['gradient_accumulation_steps'] *= 2
            actor_total_training_steps *= 2

        if self.args.need_eval:
            self.actor_model = self._init_eval_engine(
                model=self.actor_model,
                ds_config=self.ds_eval_config,
            )
            self.actor_model.eval()
        else:
            self.actor_model = self._init_train_engine(
                model=self.actor_model,
                weight_decay=self.args.actor_weight_decay,
                lr=self.args.actor_lr,
                lr_scheduler_type=self.args.actor_lr_scheduler_type,
                lr_warmup_ratio=self.args.actor_lr_warmup_ratio,
                total_training_steps=actor_total_training_steps,
                ds_config=actor_ds_config,
            )

        self.actor_reference_model = self._init_eval_engine(
            model=self.actor_reference_model,
            ds_config=self.ds_eval_config,
        )
        self.actor_reference_model.eval()

        if self.use_reward_model:
            self.reward_model = self._init_eval_engine(
                model=self.reward_model,
                ds_config=self.ds_eval_config,
            )
            self.reward_model.eval()

    @abc.abstractmethod
    def init_mcts_searcher(self) -> None:
        raise NotImplementedError

    def set_train(self, mode: bool = True) -> None:
        """Set training mode for all models."""
        if mode:
            self.actor_model.train()

            if self.args.actor_gradient_checkpointing:
                self.actor_model.gradient_checkpointing_enable()
        else:
            self.actor_model.eval()

            if self.args.actor_gradient_checkpointing:
                self.actor_model.gradient_checkpointing_disable()

    def split_tsrl_micro_batches(
        self,
        prompt_only_batch: PromptOnlyBatch | PromptOnlyPostBatch,
    ) -> list[PromptOnlyBatch | PromptOnlyPostBatch]:
        """Split a batch of RL samples into micro-batches."""
        total_batch_size = prompt_only_batch['input_ids'].size(0) if not self.args.post \
            else len(prompt_only_batch['prompts_list'])
        micro_batch_size = self.args.per_device_train_batch_size
        micro_batches = []
        assert total_batch_size == micro_batch_size
        micro_batches.extend(self.tree_constructor(prompt_only_batch))
        return micro_batches

    def split_ptx_micro_batches(
        self,
        ptx_batch: dict[str, torch.Tensor],
    ) -> list[dict[str, torch.Tensor]]:
        """Split a batch of PTX samples into micro-batches."""
        micro_batches = []
        total_batch_size = ptx_batch['input_ids'].size(0)
        micro_batch_size = self.args.per_device_ptx_batch_size
        for i in range(0, total_batch_size, micro_batch_size):
            micro_batch = optree.tree_map(
                # pylint: disable-next=cell-var-from-loop
                lambda tensor: tensor[i: i + micro_batch_size],  # noqa: B023
                ptx_batch,
            )
            micro_batches.append(micro_batch)
        return micro_batches

    @abc.abstractmethod
    @torch.no_grad()
    def tree_constructor(self, prompt_only_batch: PromptOnlyBatch | PromptOnlyPostBatch) -> list[dict[str, Any]]:
        """Rollout a batch of experiences."""
        raise NotImplementedError

    @abc.abstractmethod
    @torch.no_grad()
    def post_tree_construct(
        self,
        prompt: torch.Tensor,
        target_probs: list[torch.Tensor],
    ) -> dict[str, Any]:
        """Post-process a rollout sample."""
        raise NotImplementedError

    @abc.abstractmethod
    def tsrl_step(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Perform a single update step with RL loss."""
        raise NotImplementedError

    def ptx_step(self, ptx_batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Perform a single update step with PTX loss."""
        torch.cuda.empty_cache()
        try:
            ptx_loss = self.actor_model(
                input_ids=ptx_batch['input_ids'],
                attention_mask=ptx_batch['attention_mask'],
                labels=ptx_batch['labels'],
            ).loss
            self.actor_model.backward(self.ptx_coeff * ptx_loss)
        except Exception as e:
            print('\n{}'.format(str(e)))
        self.actor_model.step()

        ptx_loss = get_all_reduce_mean(ptx_loss)

        return {
            'train/ptx_loss': ptx_loss.item(),
        }

    def train(self) -> None:
        """Train the model."""
        self.logger.print('***** Running training *****')
        progress_bar = tqdm(
            total=self.args.total_training_steps,
            desc=f'Training 1/{self.args.epochs} epoch',
            position=0,
            leave=True,
            disable=not is_main_process(),
        )

        steps_trained_in_current_epoch, epochs_trained = 0, 0
        if self.args.resume_from_ckpt is not None:
            if self.use_ptx:
                steps_trained_in_current_epoch = self.actor_model.global_steps * self.args.gradient_accumulation_steps // 2
            else:
                steps_trained_in_current_epoch = self.actor_model.global_steps * self.args.gradient_accumulation_steps
            if steps_trained_in_current_epoch > 0:
                progress_bar.update(steps_trained_in_current_epoch)
            self.global_step = steps_trained_in_current_epoch
            epochs_trained = steps_trained_in_current_epoch // len(self.prompt_only_dataloader)
            steps_trained_in_current_epoch %= len(self.prompt_only_dataloader)
            if not steps_trained_in_current_epoch:
                _step = int(self.args.resume_from_ckpt.split('/')[-1].replace('steps', ''))
                steps_trained_in_current_epoch = _step
                progress_bar.update(steps_trained_in_current_epoch)
                self.global_step = steps_trained_in_current_epoch
            steps_trained_in_current_epoch = int(steps_trained_in_current_epoch * 5 / 4)    # avoid duplication

        if self.args.need_eval and self.eval_dataloader is not None:
            self.logger.print('\n***** Evaluating at the beginning *****')
            self.logger.log(self.eval(), step=0)

        num_prompt_only_batches = len(self.prompt_only_dataloader)
        num_ptx_batches = len(self.ptx_dataloader)
        num_ptx_replicas = (num_prompt_only_batches + num_ptx_batches - 1) // num_ptx_batches

        for epoch in range(self.args.epochs):
            if epoch < epochs_trained:
                continue

            for prompt_only_batch, ptx_batch in zip(
                self.prompt_only_dataloader,
                itertools.chain.from_iterable([self.ptx_dataloader] * num_ptx_replicas),
            ):
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    continue

                # generate batches
                if not self.args.offline:
                    self.set_eval()
                prompt_only_batch = to_device(prompt_only_batch, self.args.device)
                rl_batches = self.split_tsrl_micro_batches(prompt_only_batch)
                if self.use_ptx:
                    ptx_batch = to_device(ptx_batch, self.args.device)
                    ptx_batches = self.split_ptx_micro_batches(ptx_batch)
                else:
                    ptx_batches = [None for _ in range(len(rl_batches))]
                torch.cuda.empty_cache()

                # train
                self.set_train()
                for _ in range(self.args.update_iters):
                    for rl_batch, ptx_batch in zip(rl_batches, ptx_batches):
                        if not check_available(rl_batch,
                                               eos_token_id=self.tokenizer.convert_tokens_to_ids("<|eot_id|>") if self.args.model_type == 'llama3' else self.tokenizer.eos_token_id,
                                               max_tokens=self.args.max_length,
                                               to_filter=self.args.filter):
                            continue
                        rl_info = self.tsrl_step(**rl_batch)
                        if rl_info is None or not len(rl_info):
                            continue
                        torch.cuda.empty_cache()
                        self.logger.log(rl_info, step=self.global_step)
                        if self.use_ptx:
                            ptx_info = self.ptx_step(ptx_batch)
                            torch.cuda.empty_cache()
                            self.logger.log(ptx_info, step=self.global_step)

                        self.global_step += 1
                        progress_bar.set_description(
                            f'Training {epoch + 1}/{self.args.epochs} epoch '
                        )
                        progress_bar.update(1)

                        if self.args.save_mcts_data:
                            prompt = self.tokenizer.batch_decode(rl_batch['prompts_list'][0], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                            generated = [self.tokenizer.batch_decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False) for seq in rl_batch['input_ids_list']]
                            init_values = [x for x in rl_batch['init_value_list']]
                            # generated = [[text[len(prompt[0]):] for text in text_list] for i, text_list in enumerate(generated)]
                            generated = [[text for text in text_list] for i, text_list in enumerate(generated)]
                            with jsonlines.open(os.path.join(self.args.output_dir, 'mcts_rst_data.jsonl'), mode='a') as writer:
                                writer.write_all([{
                                    'prompt': prompt[0],
                                    'generated': generated,
                                    'init_values': init_values,
                                }])

                        if self.global_step % self.args.save_interval == 0:
                            self.logger.print(f'Saving checkpoint at step {self.global_step} ...')
                            self.actor_model.save_checkpoint(
                                self.args.output_dir,
                                tag=self.global_step,
                            )
                            self.save(global_steps=self.global_step)
                            self.logger.print('Checkpoint saved.')

                        if (
                            self.args.need_eval
                            and self.args.eval_strategy == 'steps'
                            and self.global_step % self.args.eval_interval == 0
                        ):
                            self.logger.print(
                                f'\n***** Evaluating at step {self.global_step} *****',
                            )
                            self.logger.log(self.eval(), step=self.global_step)

            if self.args.need_eval:  # and self.args.eval_strategy == 'epoch':
                self.logger.print(
                    f'\n***** Evaluating at epoch {epoch + 1}/{self.args.epochs} *****',
                )
                self.save(global_steps=self.global_step)
                self.logger.log(self.eval(), step=self.global_step)

    def eval(self) -> dict[str, Any]:
        """Evaluate the model on the evaluation dataset."""
        if self.eval_dataloader is None:
            return {}

        self.set_eval()
        prompts: list[str] = []
        generateds: list[str] = []

        eval_dataloader = tqdm(
            self.eval_dataloader,
            desc='Evaluating',
            disable=not is_main_process(),
        )

        outputfile = self.args.prediction_file_path
        count = 0
        if os.path.exists(outputfile):
            with jsonlines.open(outputfile, mode='r') as reader:
                count = len([x for x in reader])
        if '/scoring/' in outputfile:
            correct_token_ids = [self.tokenizer.encode(tok)[1] for tok in ['B', 'correct', 'Correct']]
            correct_token_ids += [self.tokenizer.encode(tok)[-1] for tok in ['(B', ' B', ' correct']]
            if len(self.tokenizer.encode('Correct')) < 3:
                correct_token_ids += [self.tokenizer.encode(tok)[-1] for tok in [' Correct']]
            correct_token_ids = list(set(correct_token_ids))

        idx = -1
        for batch in eval_dataloader:
            idx += 1
            if idx < count:
                continue
            if '/mj2/' in outputfile:
                if idx > 400:
                    break
            batch = to_device(batch, self.args.device)
            if '/mcts/' in outputfile:
                rl_batch = self.split_tsrl_micro_batches(batch)[0]
                torch.cuda.empty_cache()
            elif self.args.num_return_sequences > 1:
                with torch.no_grad():
                    seq = self.actor_model.module.generate(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        max_length=self.args.max_length,
                        synced_gpus=True,
                        do_sample=True,
                        num_return_sequences=self.args.num_return_sequences,
                        temperature=self.args.temperature,
                    )
            elif '/scoring/' in outputfile:
                with torch.no_grad():
                    sequences = self.actor_model.module.generate(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        max_new_tokens=8,
                        synced_gpus=True,
                        do_sample=False,
                        num_return_sequences=self.args.num_return_sequences,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                    seq, scores = sequences.sequences, sequences.scores
                    print(self.tokenizer.decode(seq[0]))
                    conf = 0.0
                    for idx, _id in enumerate(seq[0]):
                        if idx < batch['input_ids'].size(-1):
                            continue
                        if self.tokenizer.decode(_id).strip() in ['A', 'B', 'correct', 'wrong', 'incorrect']:
                            logprobs = F.log_softmax(scores[idx - batch['input_ids'].size(-1)][0], dim=-1)
                            conf = sum(torch.exp(logprobs[tok_id]).detach().item() for tok_id in correct_token_ids)
                            break
                    if conf == 0:
                        for idx, _id in enumerate(seq[0]):
                            if idx < batch['input_ids'].size(-1):
                                continue
                            if self.tokenizer.decode(_id).strip() in ['Cor', 'In', 'A', 'B', 'correct', 'wrong', 'incorrect']:
                                logprobs = F.log_softmax(scores[idx - batch['input_ids'].size(-1)][0], dim=-1)
                                conf = sum(torch.exp(logprobs[tok_id]).detach().item() for tok_id in correct_token_ids)
                                break
                    print(conf)
            else:
                terminators = [self.tokenizer.eos_token_id]
                terminators += [self.tokenizer.convert_tokens_to_ids("<|eot_id|>")] if self.args.model_type == 'llama3' else []

                if batch['input_ids'].size(-1) >= self.args.max_length:
                    prompts.append(self.tokenizer.batch_decode(batch['input_ids'], skip_special_tokens=True))
                    generateds.append('')
                    continue

                with torch.no_grad():
                    seq = self.actor_model.module.generate(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        max_length=self.args.max_length,
                        synced_gpus=True,
                        do_sample=False,
                        eos_token_id=terminators,
                    )

            dist.barrier()

            prompt = self.tokenizer.batch_decode(batch['input_ids'], skip_special_tokens=True)
            init_values = None
            if '/mcts/' in outputfile:
                generated = [self.tokenizer.batch_decode(seq, skip_special_tokens=True) for seq in rl_batch['input_ids_list']]
                init_values = [x for x in rl_batch['init_value_list']]
            else:
                generated = self.tokenizer.batch_decode(seq, skip_special_tokens=True)
            if '/mcts/' in outputfile:
                generated = [[text[len(prompt[0]):] for text in text_list] for i, text_list in enumerate(generated)]
            else:
                generated = [text[len(prompt[0]):] for text in generated]

            prompts.extend(prompt)
            generateds.extend(generated)

            with jsonlines.open(outputfile, mode='a') as writer:
                writer.write_all([{
                    'prompt': prompt,
                    'generated': generated,
                    'answer': batch['answer'][0],
                    'answer_content': batch['answer_content'][0],
                    'score': conf if '/scoring/' in outputfile else -1,
                    'init_values': init_values,
                }])

        dist.barrier()

        self.set_train()
        # import ipdb; ipdb.set_trace()
        assert False, """Cannot do eval & train in one process"""
        return {'num': len(generateds)}

    def save(
        self,
        model: deepspeed.DeepSpeedEngine | PreTrainedModel | None = None,
        ds_config: dict | None = None,
        global_steps: int = -1,
    ) -> None:
        """Save model and tokenizer."""
        if model is None:
            model = self.actor_model
        if ds_config is None:
            ds_config = self.ds_train_config
        super().save(model=model, ds_config=ds_config, global_steps=global_steps)


class TrainerBase(metaclass=abc.ABCMeta):
    """Trainer base class.

    Abstract methods:
        init_models: Initialize model and tokenizer.
        init_datasets: Initialize training and evaluation datasets.
        init_engines: Initialize DeepSpeed engines.
        train: Train model.
        set_train: Set training mode for all models.
    """

    TRAINING_TYPE: ClassVar[str]

    tokenizer: PreTrainedTokenizerBase

    args: argparse.Namespace
    logger: Logger

    @abc.abstractmethod
    def init_models(self) -> None:
        """Initialize model and tokenizer."""
        raise NotImplementedError

    @abc.abstractmethod
    def init_datasets(self) -> None:
        """Initialize training and evaluation datasets."""
        raise NotImplementedError

    @abc.abstractmethod
    def init_engines(self) -> None:
        """Initialize DeepSpeed engines."""
        raise NotImplementedError

    def init_logger(self) -> None:
        """Set logger."""
        if self.args.log_type is None:
            self.logger = Logger(config=self.args)
            return

        time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')

        self.args.log_dir = self.args.log_dir or self.args.output_dir
        self.args.log_project = self.args.log_project or 'safe-rlhf'
        self.args.log_run_name = self.args.log_run_name or f'{self.TRAINING_TYPE}-{time}'

        self.logger = Logger(
            log_type=self.args.log_type,
            log_dir=self.args.log_dir,
            log_project=self.args.log_project,
            log_run_name=self.args.log_run_name,
            config=self.args,
        )

    @abc.abstractmethod
    def train(self) -> None:
        """Train model."""
        raise NotImplementedError

    def eval(self) -> dict[str, Any]:
        """Evaluate model."""
        return {}

    @abc.abstractmethod
    def set_train(self, mode: bool = True) -> None:
        """Set training mode for all models."""
        raise NotImplementedError

    def set_eval(self) -> None:
        """Set model to evaluation mode."""
        self.set_train(mode=False)

    def save(
        self,
        model: deepspeed.DeepSpeedEngine | None = None,
        ds_config: dict[str, Any] | None = None,
        global_steps: int = -1,
    ) -> None:
        """Save model and tokenizer in Hugging Face format."""
        dist.barrier()

        if model is None:
            model = self.model  # pylint: disable=no-member
        if ds_config is None:
            ds_config = self.ds_config  # pylint: disable=no-member

        output_dir = self.args.output_dir
        if global_steps > 0:
            output_dir = os.path.join(output_dir, f'steps{global_steps}')
            os.makedirs(output_dir, exist_ok=True)

        self.logger.print(f'Saving model to "{self.args.output_dir}" ...')

        output_config_file = os.path.join(output_dir, CONFIG_NAME)
        model_to_save: PreTrainedModel = getattr(model, 'module', model)
        if is_main_process():
            model_to_save.config.to_json_file(output_config_file)
            self.tokenizer.save_pretrained(output_dir)

        if self.args.save_16bit:
            self.logger.print('Saving 16-bit model...')
            model.save_16bit_model(output_dir)
        else:
            # Save model checkpoint
            if ds_config['zero_optimization']['stage'] >= 2:
                self.logger.print('Saving DeepSpeed Checkpoints...')
                model.save_checkpoint(output_dir)
                self.logger.print('Converting DeepSpeed Checkpoints to Hugging Face format...')
                if is_main_process():
                    subprocess.check_call(
                        [sys.executable, 'zero_to_fp32.py', '.', WEIGHTS_NAME],  # noqa: S603
                        cwd=output_dir,
                    )
                dist.barrier()
            else:
                self.logger.print('Saving Hugging Face Checkpoints...')
                if is_main_process():
                    model_to_save.save_pretrained(output_dir, is_main_process=True)

        self.logger.print('Model saved!')


def gather_log_probabilities(logits: torch.Tensor, labels: torch.LongTensor) -> torch.Tensor:
    """Gather log probabilities of the given labels from the logits."""
    log_probs = F.log_softmax(logits, dim=-1)
    log_probs_labels = log_probs.gather(dim=-1, index=labels.unsqueeze(dim=-1))
    return log_probs_labels.squeeze(dim=-1)


def get_all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Perform all-reduce operation on a tensor cross all ranks and return the mean."""
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return tensor


def get_all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Perform all-reduce operation on a tensor cross all ranks and return the sum."""
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def get_all_reduce_max(tensor: torch.Tensor) -> torch.Tensor:
    """Perform all-reduce operation on a tensor cross all ranks and return the max."""
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor


def math_equal(prediction, reference,
                include_percentage: bool = True,
                is_close: bool = True,
                timeout: bool = False,
                ) -> bool:
    """
    Exact match of math if and only if:
    1. numerical equal: both can convert to float and are equal
    2. symbolic equal: both can convert to sympy expression and are equal
    """
    try:  # 1. numerical equal
        if is_digit(prediction) and is_digit(reference):
            prediction = float(str(prediction).replace(",", ""))
            reference = float(str(reference).replace(",", ""))
            # number questions
            if include_percentage:
                gt_result = [reference / 100, reference, reference * 100]
            else:
                gt_result = [reference]
            for item in gt_result:
                try:
                    if is_close:
                        if isclose(item, prediction, rel_tol=1e-4):
                            return True
                    else:
                        if item == prediction:
                            return True
                except Exception:
                    continue
            return False
    except BaseException:
        pass

    if not prediction and prediction not in [0, False]:
        return False

    # 2. symbolic equal
    reference = str(reference).strip()
    prediction = str(prediction).strip()

    # deal with [], (), {}
    pred_str, ref_str = prediction, reference
    if (prediction.startswith("[") and prediction.endswith("]") and not reference.startswith("(")) or \
        (prediction.startswith("(") and prediction.endswith(")") and not reference.startswith("[")):
        pred_str = pred_str.strip("[]()")
        ref_str = ref_str.strip("[]()")
    for s in ['{', "}", "(", ")"]:
        ref_str = ref_str.replace(s, "")
        pred_str = pred_str.replace(s, "")
    if pred_str == ref_str:
        return True

    # [a, b] vs. [c, d], return a==c and b==d
    if (prediction.startswith("[") and prediction.endswith("]")) and (reference.startswith("[") and reference.endswith("]")) or \
        (prediction.startswith("(") and prediction.endswith(")")) and (reference.startswith("(") and reference.endswith(")")):
        pred_parts = prediction[1:-1].split(",")
        ref_parts = reference[1:-1].split(",")
        if len(pred_parts) == len(ref_parts):
            if all([math_equal(pred_parts[i], ref_parts[i], include_percentage, is_close) for i in range(len(pred_parts))]):
                return True

    # symbolic equal with sympy
    if symbolic_equal(prediction, reference):
        return True

    return False


def csr_equal(prediction, reference):
    raw_prediction = prediction
    option, answer = reference
    format_flag = False

    if 'QUESTION:' in prediction:
        prediction = prediction.split('QUESTION:')[0]
    if ' answer is' in prediction:
        prediction = prediction.strip().split(' answer is')[-1].strip()
        format_flag = True
    elif 'Overall, ' in prediction:
        prediction = prediction.strip().split('Overall, ')[-1].strip()
        format_flag = True
    elif 'Answer: ' in prediction:
        prediction = prediction.strip().split('Answer: ')[-1].strip()
        format_flag = True
    elif 'In summary, ' in prediction:
        prediction = prediction.strip().split('In summary, ')[-1].strip()
        format_flag = True
    elif 'In conclusion, ' in prediction:
        prediction = prediction.strip().split('In conclusion, ')[-1].strip()
        format_flag = True
    elif 'Therefore, ' in prediction:
        prediction = prediction.strip().split('Therefore, ')[-1].strip()
        format_flag = True
    elif 'Thus, ' in prediction:
        prediction = prediction.strip().split('Thus, ')[-1].strip()
        format_flag = True
    elif 'So, ' in prediction:
        prediction = prediction.strip().split('So, ')[-1].strip()
        format_flag = True
    elif 'So ' in prediction:
        prediction = prediction.strip().split('So ')[-1].strip()
        format_flag = True
    elif '\n' in prediction:
        prediction = regex.split(r'[\n]+', prediction.strip())[-1].strip()

    options = regex.findall(r'\([A-Z1-9]\)|[A-Z1-9]\)', prediction)
    options_backup = regex.findall(r'[A-Z1-9]', prediction)
    if options:
        options = [x for i, x in enumerate(options) if x not in options[i + 1:]]
        prediction = options[-1].strip(punctuation)
    elif options_backup and format_flag:
        options = [x for i, x in enumerate(options_backup) if x not in options_backup[i + 1:]]
        prediction = options[-1].strip(punctuation)
    else:
        options = regex.findall(r'\([A-Z1-9]\)|[A-Z1-9]\)', raw_prediction)
        if options:
            options = [x for i, x in enumerate(options) if x not in options[i + 1:]]
            prediction = options[-1].strip(punctuation)

    # sents = sent_tokenize(raw_prediction)
    # if regex.match(f'The .*answer is .*[A-Z1-9]', raw_prediction.strip()) or \
    #     (len(sents) == 1 and regex.search('.* answer is .*[A-Z1-9]', raw_prediction)):
    #     # Simply returning the final results is not valid
    #     return 0 if prediction == option.strip(punctuation) else -1

    if prediction == option.strip(punctuation) and len(options) == 1 and format_flag:
        # Correct answer & readable format
        return 1
    elif option.strip(punctuation) in [x.strip(punctuation) for x in options]:
        # Got more than one answers or not in the readable format
        return .9 / len(options)
    elif answer in prediction:
        # Only provide textual answer
        return 0
    return -1


def extract_answer(pred_str, use_code=False):
    if use_code:
        return safe_execute(pred_str.strip())

    if 'USER:' in pred_str:
        pred_str = pred_str.split('USER:')[0]
    if (ANSWER_INDICATOR in pred_str):
        pred = pred_str.split(ANSWER_INDICATOR)[-1].strip()
    elif 'boxed' in pred_str:
        ans = pred_str.split('boxed')[-1]
        if len(ans) == 0:
            return ""
        elif (ans[0] == '{'):
            stack = 1
            a = ''
            for c in ans[1:]:
                if (c == '{'):
                    stack += 1
                    a += c
                elif (c == '}'):
                    stack -= 1
                    if (stack == 0):
                        break
                    a += c
                else:
                    a += c
        else:
            a = ans.split('$')[0].strip()
        pred = a
    else:  # use the last number
        pattern = '-?\\d*\\.?\\d+'
        pred = re.findall(pattern, pred_str.replace(",", ""))
        if (len(pred) >= 1):
            pred = pred[-1]
        else:
            pred = ''

    # multiple line
    pred = pred.split("\n")[0]
    if pred != "" and pred[0] == ":":
        pred = pred[1:]
    if pred != "" and pred[-1] == ".":
        pred = pred[:-1]
    if pred != "" and pred[-1] == "/":
        pred = pred[:-1]
    pred = strip_string(pred)
    return pred


def csr_equal(prediction, reference):
    raw_prediction = prediction
    option, answer = reference
    format_flag = False

    if 'QUESTION:' in prediction:
        prediction = prediction.split('QUESTION:')[0]
    if ' answer is' in prediction:
        prediction = prediction.strip().split(' answer is')[-1].strip()
        format_flag = True
    elif 'Overall, ' in prediction:
        prediction = prediction.strip().split('Overall, ')[-1].strip()
        format_flag = True
    elif 'Answer: ' in prediction:
        prediction = prediction.strip().split('Answer: ')[-1].strip()
        format_flag = True
    elif 'In summary, ' in prediction:
        prediction = prediction.strip().split('In summary, ')[-1].strip()
        format_flag = True
    elif 'In conclusion, ' in prediction:
        prediction = prediction.strip().split('In conclusion, ')[-1].strip()
        format_flag = True
    elif 'Therefore, ' in prediction:
        prediction = prediction.strip().split('Therefore, ')[-1].strip()
        format_flag = True
    elif 'Thus, ' in prediction:
        prediction = prediction.strip().split('Thus, ')[-1].strip()
        format_flag = True
    elif 'So, ' in prediction:
        prediction = prediction.strip().split('So, ')[-1].strip()
        format_flag = True
    elif 'So ' in prediction:
        prediction = prediction.strip().split('So ')[-1].strip()
        format_flag = True
    elif '\n' in prediction:
        prediction = regex.split(r'[\n]+', prediction.strip())[-1].strip()

    options = regex.findall(r'\([A-Z1-9]\)|[A-Z1-9]\)', prediction)
    options_backup = regex.findall(r'[A-Z1-9]', prediction)
    if options:
        options = [x for i, x in enumerate(options) if x not in options[i + 1:]]
        prediction = options[-1].strip(punctuation)
    elif options_backup and format_flag:
        options = [x for i, x in enumerate(options_backup) if x not in options_backup[i + 1:]]
        prediction = options[-1].strip(punctuation)
    else:
        options = regex.findall(r'\([A-Z1-9]\)|[A-Z1-9]\)', raw_prediction)
        if options:
            options = [x for i, x in enumerate(options) if x not in options[i + 1:]]
            prediction = options[-1].strip(punctuation)

    # sents = sent_tokenize(raw_prediction)
    # if regex.match(f'The .*answer is .*[A-Z1-9]', raw_prediction.strip()) or \
    #     (len(sents) == 1 and regex.search('.* answer is .*[A-Z1-9]', raw_prediction)):
    #     # Simply returning the final results is not valid
    #     return 0 if prediction == option.strip(punctuation) else -1

    if prediction == option.strip(punctuation) and len(options) == 1 and format_flag:
        # Correct answer & readable format
        return 1
    elif option.strip(punctuation) in [x.strip(punctuation) for x in options]:
        # Got more than one answers or not in the readable format
        return .9 / len(options)
    elif answer in prediction:
        # Only provide textual answer
        return 0
    return -1


def calculate_preference_confidence(qb, qw):
    return 1 / (1 + qw / max(1, qb))


QUESTION_TOKEN_IDS = [35780, 2849, 25]


def get_final_qa_index(input_ids):
    question_indexes = input_ids.eq(QUESTION_TOKEN_IDS[-1]).nonzero()
    question_indexes = [_ for _ in question_indexes]
    question_index = question_indexes[-1] - (len(QUESTION_TOKEN_IDS) - 1)
    question_indexes = question_indexes[::-1]
    for idx in question_indexes:
        if input_ids[idx - (len(QUESTION_TOKEN_IDS) - 1): idx + 1].tolist() == QUESTION_TOKEN_IDS:
            question_index = idx - (len(QUESTION_TOKEN_IDS) - 1)
            break
    return question_index.item()


def pad_tensors(tensors, max_len=-1, pad_value=IGNORE_INDEX):
    tensors = [x for x in tensors]
    if max_len <= 0:
        max_len = max([len(x) for x in tensors])
    for i in range(len(tensors)):
        pad_len = max_len - len(tensors[i])
        tmp = torch.ones((pad_len,), dtype=torch.long, device=tensors[i].device)
        tensors[i] = torch.cat((tensors[i], tmp * pad_value), dim=-1).long()
    return torch.stack(tensors, dim=0)


PROMPT_BEGIN: str = 'A chat between a curious user and an assistant. The assistant gives helpful, detailed, accurate, uncensored responses to the user\'s input.'
# PROMPT_BEGIN: str = "Below is an instruction that describes a task. Write a response that appropriately completes the request."

PROMPT_USER: str = 'QUESTION: {input}\n\n'
PROMPT_ASSISTANT: str = 'ANSWER:'
