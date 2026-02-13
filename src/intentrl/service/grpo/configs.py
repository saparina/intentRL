# coding=utf-8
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

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

import trl


@dataclass
class GRPOConfig(trl.GRPOConfig):
    """
    Extended GRPO config with additional training options.
    """

    system_prompt: Optional[str] = field(
        default=None,
        metadata={"help": "The optional system prompt to use."},
    )
    hub_model_revision: Optional[str] = field(
        default="main", metadata={"help": "The Hub model branch to push the model to."}
    )
    overwrite_hub_revision: bool = field(default=False, metadata={"help": "Whether to overwrite the Hub revision."})
    push_to_hub_revision: bool = field(default=False, metadata={"help": "Whether to push to a Hub revision/branch."})
    wandb_entity: Optional[str] = field(
        default=None,
        metadata={"help": ("The entity to store runs under.")},
    )
    wandb_project: Optional[str] = field(
        default=None,
        metadata={"help": ("The project to store runs under.")},
    )
    wandb_run_group: Optional[str] = field(
        default=None,
        metadata={"help": ("The group to store runs under.")},
    )
    wandb_run_name: Optional[str] = field(
        default=None,
        metadata={"help": ("The name for the wandb run.")},
    )
    # vLLM integration flags (parsed from recipes; optional in our script)
    use_vllm: bool = field(
        default=False,
        metadata={"help": "Whether to use vLLM for generation (requires running server or local LLM)."},
    )
    vllm_server_host: Optional[str] = field(
        default="localhost",
        metadata={"help": "vLLM server host when using server mode."},
    )
    vllm_server_port: int = field(
        default=14000,
        metadata={"help": "vLLM server port when using server mode."},
    )
    vllm_gpu_memory_utilization: Optional[float] = field(
        default=None,
        metadata={"help": "Target GPU memory utilization for vLLM (server/local)."},
    )
    vllm_device: Optional[str] = field(
        default=None,
        metadata={"help": "Device selection for vLLM (e.g., 'auto', 'cuda:0')."},
    )
    vllm_max_model_len: Optional[int] = field(
        default=None,
        metadata={"help": "Override for max model length used by vLLM."},
    )
    # Convenience logging fields present in recipes
    log_completions: bool = field(
        default=False,
        metadata={"help": "Log sampled completions during training/eval (if supported)."},
    )
    num_completions_to_print: int = field(
        default=0,
        metadata={"help": "How many completions to print/log per step (if supported)."},
    )
    save_total_limit: int = field(
        default=3,
        metadata={"help": "Maximum number of checkpoints to keep. Older ones are deleted."}
    )
    # Full prompt objects
    user_prompt: Optional[Any] = field(
        default=None,
        metadata={"help": "User prompt configuration object (template, variables, etc.)."},
    )

    # Training strategy
    train_full_model: bool = field(
        default=False,
        metadata={"help": "If true, disable PEFT/LoRA and train all base model weights."},
    )

    # Dataloader behavior
    shuffle_training: bool = field(
        default=True,
        metadata={"help": "If false, do not shuffle the training dataset (sequential sampling)."},
    )
    
    # Reward computation mode
    do_reward_compute: bool = field(
        default=False,
        metadata={"help": "If true, only compute rewards and exit (skip training)."},
    )


@dataclass
class SFTConfig(trl.SFTConfig):
    """
    Extended SFT config with additional training options.
    """

    system_prompt: Optional[str] = field(
        default=None,
        metadata={"help": "The optional system prompt to use for benchmarking."},
    )
    hub_model_revision: Optional[str] = field(
        default="main",
        metadata={"help": "The Hub model branch to push the model to."},
    )
    overwrite_hub_revision: bool = field(default=False, metadata={"help": "Whether to overwrite the Hub revision."})
    push_to_hub_revision: bool = field(default=False, metadata={"help": "Whether to push to a Hub revision/branch."})
    wandb_entity: Optional[str] = field(
        default=None,
        metadata={"help": ("The entity to store runs under.")},
    )
    wandb_project: Optional[str] = field(
        default=None,
        metadata={"help": ("The project to store runs under.")},
    )
    wandb_run_group: Optional[str] = field(
        default=None,
        metadata={"help": ("The group to store runs under.")},
    )
    wandb_run_name: Optional[str] = field(
        default=None,
        metadata={"help": ("The name for the wandb run.")},
    )

    dataset_path: str = field(
        default=None,
        metadata={"help": "Dataset path."}
    )

    template_name: str = field(
        default="think",
        metadata={
            "help": "template_name",
            "choices": ["think", "ddl"],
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

    # Training strategy
    train_full_model: bool = field(
        default=False,
        metadata={"help": "If true, disable PEFT/LoRA and train all base model weights."},
    )

    # Dataloader behavior
    shuffle_training: bool = field(
        default=True,
        metadata={"help": "If false, do not shuffle the training dataset (sequential sampling)."},
    )

    chat_template_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the chat template file."},
    )


@dataclass
class GRPOScriptArguments(trl.ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format', 'reasoning_steps', 'cosine', 'repetition_penalty', 'length', 'tag_count', 'code', 'ioi_code', 'code_format', 'soft_overlong_punishment'.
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
        max_completion_len (`int`):
            Maximum number of tokens in completion.
        soft_punish_cache (`int`):
            Minimum number of tokens in completion.
    """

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
            "choices": ["python", "javascript", "r", "java", "bash", "cpp"],
        },
    )
    code_eval_test_batch_size: int = field(
        default=1,
        metadata={
            "help": "for each generation, evaluate these many test cases in parallel, then check if any of them failed (0 score): if so stop evaluating; otherwise continue with the next batch of test cases. Useful to avoid overloading the eval server + save time on wrong solutions"
        },
    )
    
    # Banded rewards parameters
    banded_rewards_nu: Optional[float] = field(
        default=None,
        metadata={
            "help": "Band width parameter for banded rewards. Must be in [0, 1). If None, uses auto value of 1/(2*m). nu=0.1 means use upper 90% slice of gap."
        },
    )
    banded_rewards_lower: str = field(
        default="present",
        metadata={
            "help": "How to set lower neighbor for banded rewards. Options: 'present' (use next-lower recall that appears) or 'step' (use r_t - 1/m)",
            "choices": ["present", "step"],
        },
    )
    parallel_code_exec_per_proc: int = field(
        default=2,
        metadata={
            "help": "Number of parallel E2B code executions per process. Default of 2 is suitable for the Free Hobby tier of E2B with 8 GPUs used for training."
        },
    )

    dataset_prompt_column: str = field(
        default="prompt",
        metadata={"help": "Column to use as prompts for training."},
    )

    e2b_router_url: Optional[str] = field(
        default=None,
        metadata={"help": "URL for the E2B router. See scripts/e2b_router.py"},
    )

    morph_router_url: Optional[str] = field(
        default=None,
        metadata={"help": "URL for the MorphCloud router. See scripts/morph_router.py"},
    )

    code_provider: Optional[str] = field(
        default="e2b",
        metadata={
            "help": "Provider for code execution. Options: 'e2b', 'local', 'morph'.",
            "choices": ["e2b", "local", "morph"],
        },
    )

    ioi_provider: Optional[str] = field(
        default="piston",
        metadata={
            "help": "Provider for IOI code execution. Options: 'piston', 'morph'.",
            "choices": ["piston", "morph"],
        },
    )

    max_completion_len: int = field(
        default=16384,
        metadata={"help": "Maximum number of characters in completion."},
    )
    soft_punish_cache: int = field(
        default=4096,
        metadata={"help": "Minimum number of characters in completion."},
    )
