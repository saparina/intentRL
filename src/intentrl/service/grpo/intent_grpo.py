# Copyright 2025 The HuggingFace Team. All rights reserved.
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
import dataclasses
import json
import logging
import os
import random
import sys
import datetime
from dataclasses import dataclass, field
from typing import Dict, Optional, Callable, List, Literal

import datasets
import torch
import transformers

from transformers import set_seed
from transformers.trainer import TRAINER_STATE_NAME
from transformers.trainer_callback import ExportableState
from transformers.trainer_utils import get_last_checkpoint, PREFIX_CHECKPOINT_DIR

import hydra
from omegaconf import DictConfig

from intentrl.service.grpo.configs import GRPOConfig
from intentrl.service.grpo.rewards import (
    get_predict_columns_from_schema,
    AmbrosiaMetricsE2EReward,
    AbgCoQAMetricsE2EReward,
)

from intentrl.service.grpo.model_utils import get_model, get_tokenizer

from intentrl.service.process.dataset_processor import DatasetProcessor, DatasetConfig
from intentrl.service.grpo.wandb_logging import init_wandb_training
from intentrl.service.grpo.reward_computation import compute_rewards_only
from trl import GRPOTrainer
from trl import (ModelConfig, ScriptArguments, get_peft_config)

logger = logging.getLogger(__name__)


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format', 'reasoning_steps', 'cosine', 'repetition_penalty', 'length', 'tag_count', 'code', 'code_format'.
        cosine_min_value_wrong (`float`):
            Minimum reward for cosine scaling for wrong answers.
        cosine_max_value_wrong (`float`):
            Maximum reward for cosine scaling for wrong answers.
        cosine_min_value_correct (`float`):
            Minimum reward for cosine scaling for correct answers.
        cosine_max_value_correct (`float`):
            Maximum reward for cosine scaling for correct answers.
        cosine_max_len (`int`):
            Maximum length for cosine scaling.
        code_language (`str`):
            Language for code format reward.
    """
    dataset_path: str = field(
        default=None,
        metadata={"help": "Dataset path."}
    )
    benchmark_types: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "For AmbiQT: list of benchmark types to include (e.g., ['tbl-synonyms','col-synonyms'])."
        },
    )
    # Raw dataset mode (no converted JSON)
    dataset_type: Optional[str] = field(
        default=None,
        metadata={"help": "Raw dataset type: ambrosia or ambiqt", "choices": ["ambrosia", "ambiqt"]},
    )
    dataset_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the dataset for raw mode"},
    )
    use_modified_db: bool = field(
        default=False,
        metadata={"help": "Use modified DB paths (AmbiQT) in raw mode"},
    )
    dataset_train_split: str = field(
        default="train",
        metadata={"help": "Train split name for raw mode (e.g., train)"},
    )
    dataset_test_split: str = field(
        default="dev",
        metadata={"help": "Eval split name for raw mode (e.g., dev/validation/test)"},
    )
    use_disambiguation: bool = field(
        default=False,
        metadata={"help": "Use disambiguation instruction with interpretations (raw mode)"},
    )
    all_correct_outputs: bool = field(
        default=False,
        metadata={"help": "Join all gold SQLs separated by blank line (raw mode)"},
    )
    data_filter: str = field(
        default="ambiguous_only",
        metadata={
            "help": "Data filter for Ambrosia dataset: 'ambiguous_only', 'unambiguous_only', or 'both' (raw mode)",
            "choices": ["ambiguous_only", "unambiguous_only", "both"]
        },
    )
    balance_ambiguous_questions: bool = field(
        default=False,
        metadata={
            "help": "Balance ambiguous questions so each appears number of times equal to its interpretations count (training only)"
        },
    )
    balance_strategy: str = field(
        default="upsample",
        metadata={
            "help": "Strategy for balancing: 'upsample' (duplicate ambiguous) or 'downsample' (reduce unambiguous)"
        },
    )
    balance_seed: Optional[int] = field(
        default=None,
        metadata={
            "help": "Seed for reproducible random selection in downsampling strategy"
        },
    )

    # Maximum allowed interpretations per sample for reward calculation
    max_interpretations: Optional[int] = field(
        default=None,
        metadata={
            "help": "If set, zero reward when a completion yields more than this many interpretations."
        },
    )

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format", "tag_count"],
        metadata={
            "help": "List of reward functions. Possible values: 'accuracy', 'format', 'reasoning_steps', 'cosine', 'repetition_penalty', 'length', tag_count', 'code', 'code_format'"
        },
    )
    cosine_min_value_wrong: float = field(
        default=0.0,
        metadata={"help": "Minimum reward for wrong answers"},
    )
    cosine_max_value_wrong: float = field(
        default=-0.5,
        metadata={"help": "Maximum reward for wrong answers"},
    )
    cosine_min_value_correct: float = field(
        default=0.5,
        metadata={"help": "Minimum reward for correct answers"},
    )
    cosine_max_value_correct: float = field(
        default=1.0,
        metadata={"help": "Maximum reward for correct answers"},
    )
    cosine_max_len: int = field(
        default=1000,
        metadata={"help": "Maximum length for scaling"},
    )
    repetition_n_grams: int = field(
        default=3,
        metadata={"help": "Number of n-grams for repetition penalty reward"},
    )
    repetition_max_penalty: float = field(
        default=-1.0,
        metadata={"help": "Maximum (negative) penalty for for repetition penalty reward"},
    )
    code_language: str = field(
        default="python",
        metadata={
            "help": "Language for code format reward. Based on E2B supported languages https://e2b.dev/docs/code-interpreting/supported-languages",
            "choices": ["python", "javascript", "r", "java", "bash"],
        },
    )
    template_name: str = field(
        default="think",
        metadata={
            "help": "template_name",
            "choices": ["think", "ddl", "ambig", "simple"],
        },
    )
    max_train_prompt_len: Optional[int] = field(
        default=7000,
        metadata={
            "help": "If set, the `max_model_len` to use for vLLM. This can be useful when running with reduced "
                    "`vllm_gpu_memory_utilization`, leading to a reduced KV cache size. If not set, vLLM will use the model "
                    "context size, which might be much larger than the KV cache, leading to inefficiencies."
        },
    )
    eval_dataset_sample_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "If set, randomly sample this many examples from the evaluation dataset. If None, use the full evaluation dataset."
        },
    )
    # Interpretations and reasoning validation
    check_answer_structure: bool = field(
        default=False,
        metadata={
            "help": "Require both <answer> and </answer> tags in completion; otherwise zero reward.",
        },
    )
    min_reasoning: Optional[int] = field(
        default=None,
        metadata={
            "help": "If set, require at least this many non-whitespace chars before <answer>; otherwise zero reward.",
        },
    )
    penalize_interpretation_equals_answer: bool = field(
        default=False,
        metadata={
            "help": "If True, reward is 0 when any interpretation equals its corresponding answer (after strip+lowercase).",
        },
    )

    # Interpretations extraction settings
    interpretations_extraction_mode: Literal["soft", "hard"] = field(
        default="soft",
        metadata={
            "help": "Extraction mode: 'soft' tries <interpretations> then falls back to <answer>; 'hard' uses only the configured parse function.",
            "choices": ["soft", "hard"],
        },
    )

    # Dataset grouping controls (raw mode)
    grouping_mode: Optional[str] = field(
        default=None,
        metadata={
            "help": "Grouping strategy, e.g., 'unambig_1_ambig_3_cycle'"
        },
    )
    grouping_seed: Optional[int] = field(
        default=None,
        metadata={
            "help": "Seed for grouping randomness"
        },
    )
    grouping_repeats: int = field(
        default=1,
        metadata={
            "help": "How many full grouped cycles to repeat"
        },
    )

    grouping_end_after_all_unambig: bool = field(
        default=False,
        metadata={
            "help": "If True, each cycle ends only after ALL unambiguous items have been drawn once. If False, each cycle ends after len(entries) items."
        },
    )
    grouping_unambig_limit: Optional[int] = field(
        default=None,
        metadata={
            "help": "For 'all_ambig_limited_unambig' grouping mode: max number of unambiguous examples to include."
        },
    )
    grouping_ambig_limit: Optional[int] = field(
        default=None,
        metadata={
            "help": "For 'all_unambig_limited_ambig' grouping mode: max number of ambiguous examples to include."
        },
    )

# Format into conversation
def make_map_fn(split, dataset_name="bird", template_name="think", system_prompt=None):
    def process_fn(example: Dict, idx):
        prompt = []

        if system_prompt is not None:
            # For now, just use the system prompt name directly
            # In a real implementation, you'd load the actual prompt content from config
            if len(system_prompt) > 0:
                prompt.append({"role": "system", "content": system_prompt})

        # Use the instruction directly from the example
        # The prompt formatting should be handled by the dataset processor
        instruction = example.get('instruction', '')
        if example.get('input'):
            instruction += '\n' + example.get('input', '')
        prompt.append({"role": "user", "content": instruction})

        sql = example["output"]
        question_id = example["id"]
        db_id = example["db_id"]

        if isinstance(sql, dict):
            sql = get_predict_columns_from_schema(sql)

        ground_truth = {
            "dataset_name": dataset_name,
            "split": split,
            'question_id': question_id,
            "db_id": db_id,
            "sql": sql,
            "db_file": example.get("db_file", ""),
            "schema": example.get("schema", ""),
            "question": example.get("question", ""),
            "is_ambiguous": example.get("is_ambiguous", ""),
            "gold_answers_json": example.get("gold_answers_json", None),
            "context": example.get("context", ""),
        }

        result = {
            "prompt": prompt,
            "ground_truth": ground_truth,
            "is_ambiguous": example.get("is_ambiguous", ""),
        }

        return result

    return process_fn


class GRPOTrainer2(GRPOTrainer):

    def _save_checkpoint(self, model, trial):
        # In all cases, including ddp/dp/deepspeed, self.model is always a reference to the model we
        # want to save except FullyShardedDDP.

        # Save model checkpoint
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

        if self.hp_search_backend is None and trial is None:
            self.store_flos()

        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)
        self.save_model(output_dir, _internal_call=True)

        if not self.args.save_only_model:
            # Save optimizer and scheduler
            self._save_optimizer_and_scheduler(output_dir)
            self._save_scaler(output_dir)
            # Save RNG state
            self._save_rng_state(output_dir)

        # If using DeepSpeed, persist ZeRO/optimizer state with the engine as well
        try:
            if getattr(self, "deepspeed", None) is not None and not self.args.save_only_model:
                # Save DeepSpeed partitioned checkpoints under run_dir with the same tag
                self.deepspeed.save_checkpoint(run_dir, tag=checkpoint_folder)
        except Exception as e:
            logger.warning(f"DeepSpeed save_checkpoint failed: {e}")

        # Save the Trainer state
        if self.args.should_save:
            # Update `ExportableState` callbacks and `TrainerControl` state to where we are currently
            for cb in [
                cb for cb in self.callback_handler.callbacks + [self.control] if isinstance(cb, ExportableState)
            ]:
                cb_name = cb.__class__.__name__
                cb_state = cb.state()

                if isinstance(self.state.stateful_callbacks[cb_name], list):
                    self.state.stateful_callbacks[cb_name].append(cb_state)
                else:
                    self.state.stateful_callbacks[cb_name] = cb_state
            try:
                save_json_path = os.path.join(output_dir, TRAINER_STATE_NAME)
                state_data = dataclasses.asdict(self.state)
                new_data = {}
                for k, v in state_data.items():
                    if k == 'learning_rate' or isinstance(v, torch.Tensor):
                        new_data[k] = v.tolist()
                    else:
                        new_data[k] = v
                json_string = json.dumps(new_data, indent=2, sort_keys=True) + "\n"
                with open(save_json_path, "w", encoding="utf-8") as f:
                    f.write(json_string)
                with open(save_json_path.replace(".json", ".txt"), "w", encoding='utf-8') as f:
                    f.writelines(str(state_data))

            except Exception as e:
                logger.warning(f"save state error: {e}")

        if self.args.push_to_hub:
            self._push_from_checkpoint(output_dir)

        # Maybe delete some older checkpoints.
        if self.args.should_save:
            # Solely rely on numerical checkpoint id for rotation.
            # mtime is not reliable especially on some fuse fs in cloud environments.
            self._rotate_checkpoints(use_mtime=False, output_dir=run_dir)


def get_reward_funcs(script_args: GRPOScriptArguments, interpretations_parse_function: Optional[str] = None) -> list[Callable]:
    """Get reward functions based on configuration."""
    supported_reward_funcs = {
        "e2e_recall_precision_mixed_reward",
        "abgcoqa_e2e_mixed_nonoverlap_f1_reward",
    }
    unsupported = [name for name in script_args.reward_funcs if name not in supported_reward_funcs]
    if unsupported:
        raise ValueError(
            f"Unsupported reward funcs: {unsupported}. "
            f"Supported: {sorted(supported_reward_funcs)}"
        )

    ambrosia_metrics_e2e_reward_instance = None
    if "e2e_recall_precision_mixed_reward" in script_args.reward_funcs:
        # Parse functions that support interpretations (both XML and no-xml variants)
        ambrosia_interpretations_parse_functions = {
            "extract_interpretations_and_sqls_from_xml_answer",
            "extract_from_interpretation1_onward",
        }
        use_interpretations = interpretations_parse_function in ambrosia_interpretations_parse_functions
        ambrosia_metrics_e2e_reward_instance = AmbrosiaMetricsE2EReward(
            max_interpretations=script_args.max_interpretations,
            check_answer_structure=script_args.check_answer_structure,
            min_reasoning=script_args.min_reasoning,
            use_interpretations=use_interpretations,
            interpretations_parse_function=interpretations_parse_function,
        )

    abgcoqa_metrics_e2e_reward_instance = None
    if "abgcoqa_e2e_mixed_nonoverlap_f1_reward" in script_args.reward_funcs:
        # Parse functions that support interpretations (both XML and no-xml variants)
        abgcoqa_interpretations_parse_functions = {
            "extract_interpretations_and_answers_from_xml_answer",
            "extract_from_interpretation1_onward",
        }
        use_interpretations = interpretations_parse_function in abgcoqa_interpretations_parse_functions

        abgcoqa_metrics_e2e_reward_instance = AbgCoQAMetricsE2EReward(
            max_interpretations=script_args.max_interpretations,
            check_answer_structure=script_args.check_answer_structure,
            min_reasoning=script_args.min_reasoning,
            interpretations_extraction_mode=script_args.interpretations_extraction_mode,
            use_interpretations=use_interpretations,
            interpretations_parse_function=interpretations_parse_function,
        )

    REWARD_FUNCS_REGISTRY = {
        "e2e_recall_precision_mixed_reward": ambrosia_metrics_e2e_reward_instance.e2e_recall_precision_mixed_reward if ambrosia_metrics_e2e_reward_instance else None,
        "abgcoqa_e2e_mixed_nonoverlap_f1_reward": abgcoqa_metrics_e2e_reward_instance.e2e_mixed_nonoverlap_f1_reward if abgcoqa_metrics_e2e_reward_instance else None,
    }
    reward_funcs = [REWARD_FUNCS_REGISTRY[func] for func in script_args.reward_funcs]

    return reward_funcs


@hydra.main(version_base=None, config_path=os.getenv("INTENTRL_CONFIG_PATH", "config"), config_name="main")
def main_with_hydra(cfg: DictConfig):
    """
    Main function using Hydra configuration.
    """
    # Convert Hydra config to TRL config objects
    script_args = GRPOScriptArguments(
        dataset_name=cfg.dataset.type,  # Add dataset_name
        dataset_type=cfg.dataset.type,
        dataset_dir=cfg.dataset.dir,
        use_modified_db=cfg.dataset.use_modified_db,
        dataset_train_split=cfg.dataset.splits.get('train', 'train'),
        dataset_test_split=cfg.dataset.splits.get('test', 'test'),
        use_disambiguation=cfg.dataset.instruction_format_settings.use_disambiguation,
        all_correct_outputs=cfg.dataset.processing_options.all_correct_outputs,
        data_filter=cfg.dataset.processing_options.data_filter,
        balance_ambiguous_questions=cfg.dataset.processing_options.balance_ambiguous_questions,
        balance_strategy=cfg.dataset.processing_options.balance_strategy,
        balance_seed=cfg.dataset.processing_options.balance_seed,
        template_name=cfg.mode.template_name,
        max_train_prompt_len=cfg.model.max_train_prompt_len,
        eval_dataset_sample_size=cfg.mode.eval_dataset_sample_size,
        reward_funcs=cfg.mode.reward_funcs,
        cosine_min_value_wrong=cfg.mode.cosine_min_value_wrong,
        cosine_max_value_wrong=cfg.mode.cosine_max_value_wrong,
        cosine_min_value_correct=cfg.mode.cosine_min_value_correct,
        cosine_max_value_correct=cfg.mode.cosine_max_value_correct,
        cosine_max_len=cfg.mode.cosine_max_len,
        repetition_n_grams=cfg.mode.repetition_n_grams,
        repetition_max_penalty=cfg.mode.repetition_max_penalty,
        code_language=cfg.mode.code_language,   
        max_interpretations=cfg.mode.get('max_interpretations', None),
        check_answer_structure=cfg.mode.get('check_answer_structure', False),
        min_reasoning=cfg.mode.get('min_reasoning', None),
        penalize_interpretation_equals_answer=cfg.mode.get('penalize_interpretation_equals_answer', False),
        interpretations_extraction_mode=cfg.mode.get('interpretations_extraction_mode', 'soft'),
        # Grouping options from dataset config
        grouping_mode=cfg.dataset.processing_options.get('grouping_mode', None),
        grouping_seed=cfg.dataset.processing_options.get('grouping_seed', None),
        grouping_repeats=cfg.dataset.processing_options.get('grouping_repeats', 1),
        grouping_end_after_all_unambig=cfg.dataset.processing_options.get('grouping_end_after_all_unambig', False),
        grouping_unambig_limit=cfg.dataset.processing_options.get('grouping_unambig_limit', None),
        grouping_ambig_limit=cfg.dataset.processing_options.get('grouping_ambig_limit', None),
        benchmark_types=cfg.dataset.get('benchmark_types', None),
    )
    
    training_args = GRPOConfig(
        learning_rate=cfg.mode.learning_rate,
        num_train_epochs=cfg.mode.num_train_epochs,
        max_steps=cfg.mode.max_steps,
        per_device_train_batch_size=cfg.mode.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.mode.per_device_eval_batch_size,
        eval_accumulation_steps=cfg.mode.eval_accumulation_steps,
        gradient_accumulation_steps=cfg.mode.gradient_accumulation_steps,
        warmup_ratio=cfg.mode.warmup_ratio,
        optim=cfg.mode.optim,
        lr_scheduler_type=cfg.mode.lr_scheduler_type,
        bf16=cfg.mode.bf16,
        use_vllm=cfg.mode.use_vllm,
        # vllm_gpu_memory_utilization=cfg.mode.vllm_gpu_memory_utilization,
        vllm_server_port=cfg.mode.vllm_server_port,
        gradient_checkpointing=cfg.mode.gradient_checkpointing,
        gradient_checkpointing_kwargs=cfg.mode.gradient_checkpointing_kwargs,
        # vLLM settings: allow colocate/server selection and resource tuning
        vllm_mode=cfg.mode.get('vllm_mode', 'server'),
        vllm_tensor_parallel_size=cfg.mode.get('vllm_tensor_parallel_size', 1),
        vllm_gpu_memory_utilization=cfg.mode.get('vllm_gpu_memory_utilization', 0.3),
        vllm_max_model_length=20000,
        num_generations_eval=cfg.mode.get('num_generations_eval', cfg.mode.num_generations),
        #vllm_server_port=cfg.mode.vllm_server_port,
        output_dir=cfg.mode.output_dir,
        save_strategy=cfg.mode.save_strategy,
        save_steps=cfg.mode.save_steps,
        save_total_limit=cfg.mode.save_total_limit,
        save_only_model=cfg.mode.save_only_model,
        logging_steps=cfg.mode.logging.logging_steps,
        logging_strategy=cfg.mode.logging.logging_strategy,
        logging_first_step=cfg.mode.logging.logging_first_step,
        log_level=cfg.mode.logging.level,
        report_to=cfg.mode.logging.report_to,
        wandb_project=cfg.mode.logging.wandb_project,
        wandb_run_group=cfg.mode.logging.wandb_run_group,
        wandb_run_name=getattr(cfg, 'experiment', {}).get('name', None) + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S") if getattr(cfg, 'experiment', {}).get('name', None) else None,
        num_generations=cfg.mode.num_generations,
        system_prompt=cfg.system_prompt.content,
        # Full prompt objects
        user_prompt=cfg.user_prompt,
        seed=cfg.mode.seed,
        do_eval=cfg.mode.do_eval,
        eval_strategy=cfg.mode.eval_strategy,
        eval_steps=cfg.mode.eval_steps,
        num_completions_to_print=cfg.mode.num_completions_to_print,
        log_completions=cfg.mode.log_completions,
        max_completion_length=cfg.mode.max_completion_length,
        overwrite_output_dir=cfg.mode.overwrite_output_dir,
        resume_from_checkpoint=cfg.mode.resume_from_checkpoint,
        reward_weights=cfg.mode.reward_weights,
        use_liger_kernel=cfg.mode.use_liger_kernel,
        torch_compile=cfg.mode.torch_compile,
        loss_type=cfg.mode.loss_type,
        mask_truncated_completions=cfg.mode.mask_truncated_completions,
        train_full_model=cfg.mode.get('train_full_model', False),
        shuffle_dataset=cfg.mode.get('shuffle_training', True),
        do_reward_compute=cfg.mode.get('do_reward_compute', False),
        vllm_server_timeout=900,
        # scale_rewards=True,
    )
    
    model_args = ModelConfig(
        model_name_or_path=cfg.model.name_or_path,
        model_revision=cfg.model.revision,
        dtype=cfg.model.torch_dtype,
        attn_implementation=cfg.model.attn_implementation,
        trust_remote_code=cfg.model.tokenizer.trust_remote_code,
        lora_r=cfg.model.peft.lora_r,
        lora_alpha=cfg.model.peft.lora_alpha,
        lora_dropout=cfg.model.peft.lora_dropout,
        lora_target_modules=cfg.model.peft.target_modules,
    )
    
    # Call the existing main function
    main(script_args, training_args, model_args)

def main(script_args: GRPOScriptArguments, training_args: GRPOConfig, model_args: ModelConfig):
    # Set seed for reproducibility
    set_seed(training_args.seed)

    # torch.backends.cuda.matmul.allow_tf32=False
    # torch.backends.cudnn.allow_tf32=False

    ###############
    # Setup logging
    ###############
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Log on each process a small summary
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )

    # Check for last checkpoint
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint=}.")

    if "wandb" in training_args.report_to:
        init_wandb_training(training_args)

    # Load the dataset using unified processor
    do_eval = training_args.do_eval
    dataset = {}
    
    if not script_args.dataset_type or not script_args.dataset_dir:
        raise ValueError("Training raw mode requires --dataset_type and --dataset_dir")
    
    # Step 1: Read dataset using unified processor
    train_config = DatasetConfig(
        dataset_type=script_args.dataset_type,
        dataset_dir=script_args.dataset_dir,
        split=script_args.dataset_train_split,
        use_modified_db=script_args.use_modified_db,
        use_disambiguation=script_args.use_disambiguation,
        data_filter=script_args.data_filter,
        balance_ambiguous_questions=script_args.balance_ambiguous_questions,
        balance_strategy=script_args.balance_strategy,
        balance_seed=script_args.balance_seed,
        all_correct_outputs=script_args.all_correct_outputs,
        grouping_mode=script_args.grouping_mode,
        grouping_seed=script_args.grouping_seed,
        grouping_repeats=script_args.grouping_repeats,
        grouping_end_after_all_unambig=script_args.grouping_end_after_all_unambig,
        grouping_unambig_limit=script_args.grouping_unambig_limit,
        grouping_ambig_limit=script_args.grouping_ambig_limit,
        benchmark_types=script_args.benchmark_types,
    )
    
    print(f"Loading train dataset")
    train_processor = DatasetProcessor(train_config)
    train_entries = train_processor.read_dataset()
    print(f"Processing train dataset")
    dataset[script_args.dataset_train_split] = train_processor.process_for_training(train_entries, training_args.user_prompt)
    print(f"Train dataset loaded")
    
    # Load evaluation dataset if needed
    eval_split = script_args.dataset_test_split
    if do_eval and eval_split:
        eval_config = DatasetConfig(
            dataset_type=script_args.dataset_type,
            dataset_dir=script_args.dataset_dir,
            split=eval_split,
            use_modified_db=script_args.use_modified_db,
            use_disambiguation=script_args.use_disambiguation,
            data_filter=script_args.data_filter,
            balance_ambiguous_questions=script_args.balance_ambiguous_questions,
            balance_strategy=script_args.balance_strategy,
            balance_seed=script_args.balance_seed,
            all_correct_outputs=script_args.all_correct_outputs,
            grouping_mode=script_args.grouping_mode,
            grouping_seed=script_args.grouping_seed,
            grouping_repeats=script_args.grouping_repeats,
            grouping_end_after_all_unambig=script_args.grouping_end_after_all_unambig,
            grouping_unambig_limit=script_args.grouping_unambig_limit,
            grouping_ambig_limit=script_args.grouping_ambig_limit,
            benchmark_types=script_args.benchmark_types,
        )
        
        eval_processor = DatasetProcessor(eval_config)
        eval_entries = eval_processor.read_dataset()
        dataset[eval_split] = eval_processor.process_for_training(eval_entries, training_args.user_prompt)

    ################
    # Load tokenizer
    ################
    tokenizer = get_tokenizer(model_args, training_args)

    ##############
    # Load model #
    ##############
    logger.info("*** Loading model ***")
    model = get_model(model_args, training_args)

    if "google/gemma" in model_args.model_name_or_path:
        model.config.eos_token_id = tokenizer.eos_token_id
        model.config.eos_token = tokenizer.eos_token

    # Always derive interpretations_parse_function from the user prompt config (auto-use)
    try:
        derived_interpretations_parse_function = training_args.user_prompt['parse_function']
    except Exception as e:
        logger.warning(f"Could not derive interpretations_parse_function from user prompt: {e}")
        derived_interpretations_parse_function = None

    # Get reward functions
    reward_funcs = get_reward_funcs(script_args, interpretations_parse_function=derived_interpretations_parse_function)

    # Check if we're in reward computation mode (skip training)
    if training_args.do_reward_compute:
        # Determine which split to use for reward computation
        # Use eval_split from script_args if available, otherwise default to test split
        eval_split_key = getattr(script_args, 'eval_split', None) or script_args.dataset_test_split
        actual_split = script_args.dataset_test_split
        
        # Use eval dataset if available, otherwise use train dataset
        eval_split = script_args.dataset_test_split
        if do_eval and eval_split and eval_split in dataset:
            reward_dataset = dataset[eval_split]
            split_name_for_map = eval_split
        else:
            reward_dataset = dataset[script_args.dataset_train_split]
            split_name_for_map = script_args.dataset_train_split
        
        # Process dataset for reward computation (same as training)
        reward_dataset = datasets.Dataset.from_list(reward_dataset)
        reward_dataset = reward_dataset.map(
            function=make_map_fn(
                split_name_for_map,
                dataset_name=script_args.dataset_type or "intentrl",
                template_name=script_args.template_name,
                system_prompt=training_args.system_prompt
            ),
            with_indices=True
        )
        
        # Filter by max prompt length and ensure ground_truth is a dict
        # (HuggingFace datasets may serialize nested dicts to JSON strings)
        reward_dataset_filtered = []
        for item in reward_dataset:
            if len(item['prompt'][-1]['content']) < script_args.max_train_prompt_len:
                # Ensure ground_truth is a dict (may be serialized as JSON string by datasets)
                gt = item.get('ground_truth')
                if isinstance(gt, str):
                    try:
                        item['ground_truth'] = json.loads(gt)
                    except (json.JSONDecodeError, TypeError):
                        pass  # Keep as-is if parsing fails
                reward_dataset_filtered.append(item)
        reward_dataset = reward_dataset_filtered
        
        # Sample if specified
        if script_args.eval_dataset_sample_size is not None and script_args.eval_dataset_sample_size < len(reward_dataset):
            original_size = len(reward_dataset)
            random.seed(training_args.seed)
            reward_dataset = random.sample(reward_dataset, script_args.eval_dataset_sample_size)
            print(f"Sampled dataset from {original_size} to {len(reward_dataset)} examples")
        
        # Compute rewards and return early
        compute_rewards_only(
            script_args, training_args, model_args,
            reward_dataset, model, tokenizer, reward_funcs,
            eval_split_key, actual_split
        )
        return

    train_dataset = dataset[script_args.dataset_train_split]
    # map function expects a datasets.Dataset-like; wrap list with datasets
    train_dataset = datasets.Dataset.from_list(train_dataset)
    train_dataset = train_dataset.map(
        function=make_map_fn(script_args.dataset_train_split, dataset_name=script_args.dataset_type or "intentrl", template_name=script_args.template_name, system_prompt=training_args.system_prompt),
        with_indices=True
    )

    src_total = len(train_dataset)
    train_dataset = [item for item in train_dataset if
                     len(item['prompt'][-1]['content']) < script_args.max_train_prompt_len]
    clip_total = len(train_dataset)
    print(f"filter train total: {src_total - clip_total} = {src_total} - {clip_total}")
    dataset["train"] = train_dataset

    if do_eval:
        eval_dataset = dataset[eval_split]
        eval_dataset = datasets.Dataset.from_list(eval_dataset).map(
            function=make_map_fn(eval_split, dataset_name=script_args.dataset_type or "intentrl", template_name=script_args.template_name, system_prompt=training_args.system_prompt),
            with_indices=True
        )

        eval_dataset = [item for item in eval_dataset if
                        len(item['prompt'][-1]['content']) < script_args.max_train_prompt_len]

        print(f"len eval_dataset after filtering: {len(eval_dataset)}")

        # Sample eval_dataset if sample_size is specified
        if script_args.eval_dataset_sample_size is not None and script_args.eval_dataset_sample_size < len(eval_dataset):
            original_size = len(eval_dataset)
            random.seed(training_args.seed)  # Use same seed for reproducibility
            eval_dataset = random.sample(eval_dataset, script_args.eval_dataset_sample_size)
            print(f"Sampled eval_dataset from {original_size} to {len(eval_dataset)} examples")
        else:
            print(f"Using full eval_dataset: {len(eval_dataset)} examples")

        dataset[eval_split] = eval_dataset

    print(f"len train: {len(train_dataset)}")
    print("prompt[0]")
    if training_args.system_prompt:
        print(training_args.system_prompt + train_dataset[0]["prompt"][0]['content'] + train_dataset[0]["prompt"][1]['content'])
    else:
        print(train_dataset[0]["prompt"][0]['content'])

    #############################
    # Initialize the GRPO trainer
    #############################
    # Respect train_full_model: when true, disable PEFT by passing peft_config=None
    peft_cfg = None if getattr(training_args, "train_full_model", False) else get_peft_config(model_args)

    trainer = GRPOTrainer2(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if do_eval and training_args.eval_strategy != "no" else None,
        peft_config=peft_cfg,
        processing_class=tokenizer,
    )

    ###############
    # Training loop
    ###############
    logger.info("*** Train ***")

    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint
    
    try:
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
    except Exception as e:
        logger.warning(f"train error: {e}")
        import traceback
        traceback.print_exc()
        import pdb; pdb.set_trace()

    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    try:
        trainer.save_state()
    except Exception as e:
        logger.warning(f"save state error: {e}")

    ##################################
    # Save model and create model card
    ##################################
    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Save everything else on main process
    kwargs = {
        "dataset_name": script_args.dataset_name,
        # "data_files": data_files,
        "tags": ["open-r1"],
    }
    if trainer.accelerator.is_main_process:
        trainer.create_model_card(**kwargs)
        # Restore k,v cache for fast inference

        if hasattr(trainer.model.config, 'use_cache'):
            trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)

    ##########
    # Evaluate
    ##########
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(eval_dataset)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    #############
    # push to hub
    #############
    if training_args.push_to_hub:
        logger.info("Pushing to hub...")
        trainer.push_to_hub(**kwargs)


if __name__ == "__main__":
    # Run training with Hydra configuration
    main_with_hydra()
