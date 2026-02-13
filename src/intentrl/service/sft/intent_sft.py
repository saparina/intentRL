import json
import logging
import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import datasets
import transformers
from transformers import DataCollatorForSeq2Seq

import hydra
from omegaconf import DictConfig

from trl import ModelConfig, ScriptArguments, SFTTrainer, get_peft_config, apply_chat_template

from intentrl.service.grpo.configs import SFTConfig
from intentrl.service.grpo.model_utils import get_model, get_tokenizer
from intentrl.service.process.dataset_processor import DatasetConfig, DatasetProcessor
from intentrl.service.grpo.wandb_logging import init_wandb_training

logger = logging.getLogger(__name__)

def _attach_silver_interpretations(entries: List[Any], silver_items: List[Dict[str, Any]]) -> None:
    """
    In-place attach of silver interpretations to dataset entries, index-aligned.
    Sets entry.metadata['interpretations'] to the list from silver file (generated_interpretations).
    """
    n = min(len(entries), len(silver_items))
    for i in range(n):
        gen_interps = silver_items[i].get("generated_interpretations", [])
        if not isinstance(gen_interps, list):
            gen_interps = []
        # Ensure metadata dict
        if not hasattr(entries[i], "metadata") or entries[i].metadata is None:
            try:
                entries[i].metadata = {}
            except Exception:
                continue
        entries[i].metadata["interpretations"] = gen_interps

def _ensure_unambiguous_have_interpretation(entries: List[Any]) -> None:
    """
    For unambiguous entries without interpretations, set interpretation to the original question.
    """
    for e in entries:
        try:
            is_ambig = bool((e.metadata or {}).get("is_ambiguous", False))
            interps = (e.metadata or {}).get("interpretations", [])
            if not is_ambig and (not isinstance(interps, list) or len([x for x in interps if str(x).strip()]) == 0):
                # Use the question as the single interpretation
                if e.metadata is None:
                    e.metadata = {}
                e.metadata["interpretations"] = [str(e.input_request).strip()] if hasattr(e, "input_request") else [""]
        except Exception:
            continue


@dataclass
class SFTScriptArguments(ScriptArguments):
    """
    Script arguments for the SFT training script.

    Includes dataset loading options (raw mode) and simple prompt controls.
    """

    # Raw dataset mode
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

    # Instruction formatting / filtering
    template_name: str = field(
        default="think",
        metadata={
            "help": "template_name",
            "choices": ["think", "ddl", "ambig", "simple"],
        },
    )
    max_train_prompt_len: Optional[int] = field(
        default=7000,
        metadata={"help": "Max character length for the user prompt used for filtering."},
    )
    eval_dataset_sample_size: Optional[int] = field(
        default=None,
        metadata={"help": "If set, sample this many examples from evaluation dataset."},
    )

    # Ambrosia/AmbiQT processing controls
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
            "choices": ["ambiguous_only", "unambiguous_only", "both"],
        },
    )
    balance_ambiguous_questions: bool = field(
        default=False,
        metadata={
            "help": "Balance ambiguous questions so each appears number of times equal to its interpretations count (training only)",
        },
    )
    balance_strategy: str = field(
        default="upsample",
        metadata={
            "help": "Strategy for balancing: 'upsample' (duplicate ambiguous) or 'downsample' (reduce unambiguous)",
            "choices": ["upsample", "downsample"],
        },
    )
    balance_seed: Optional[int] = field(
        default=None,
        metadata={"help": "Seed for reproducible random selection in downsampling strategy"},
    )

    # Grouping options
    grouping_mode: Optional[str] = field(
        default=None,
        metadata={"help": "Grouping mode, e.g., 'unambig_1_ambig_3_cycle'"},
    )
    grouping_seed: Optional[int] = field(
        default=None,
        metadata={"help": "Seed for grouping shuffling/cycling"},
    )
    grouping_repeats: int = field(
        default=1,
        metadata={"help": "How many full grouping cycles to repeat"},
    )


def _to_prompt_completion_examples(system_prompt: Optional[str], parse_function_name: Optional[str] = None):
    def builder(examples: Dict[str, Any]) -> Dict[str, Any]:
        # Supports batched=True mapping
        instructions = examples.get("instruction", [])
        inputs = examples.get("input", [])
        outputs = examples.get("output", [])

        # Normalize to lists
        if not isinstance(instructions, list):
            instructions = [instructions]
        if not isinstance(inputs, list):
            inputs = [inputs] * len(instructions)
        if not isinstance(outputs, list) or (len(outputs) > 0 and not isinstance(outputs[0], (list, str))):
            # If outputs is a scalar, wrap it; if it's a list of scalars/lists, leave as is
            outputs = [outputs]

        prompts: List[List[Dict[str, str]]] = []
        completions: List[List[Dict[str, str]]] = []

        for ex_idx, (instr, inp, out) in enumerate(zip(instructions, inputs, outputs)):
            user_content = instr or ""
            if inp:
                user_content = f"{user_content}\n{inp}"

            prompt_msgs: List[Dict[str, str]] = []
            if system_prompt and len(system_prompt) > 0:
                prompt_msgs.append({"role": "system", "content": system_prompt})
            # Ensure at least one user message exists
            prompt_msgs.append({"role": "user", "content": user_content or ""})

            # Build assistant completion based on parse_function
            pf = (parse_function_name or "").strip().lower()
            if pf == "sft_extract_sqls_from_xml_answer":
                # Text2SQL: use fenced ```sql blocks inside <answer>
                if isinstance(out, list):
                    if len(out) > 0 and isinstance(out[0], list):
                        # Take first element of each group
                        flat_list = [grp[0] for grp in out if isinstance(grp, list) and len(grp) > 0]
                    else:
                        flat_list = out
                    queries = [str(x).strip().strip('`') for x in flat_list if str(x).strip()]
                else:
                    val = str(out).strip()
                    queries = [val] if val else []

                if not queries:
                    queries = [""]
                queries = queries[:5]

                lines: List[str] = ["<answer>"]
                for q in queries:
                    lines.append("```sql")
                    lines.append(q)
                    lines.append("```")
                    lines.append("")
                if lines and lines[-1] == "":
                    lines.pop()
                lines.append("</answer>")
                assistant_block = "\n".join(lines)
            elif pf == "extract_interpretations_and_sqls_from_xml_answer":
                # Interpretation + SQL answer pairs
                # Expect: out is list of SQLs aligned with examples["interpretations"]
                # Normalize outputs
                if isinstance(out, list):
                    if len(out) > 0 and isinstance(out[0], list):
                        flat_sqls = [grp[0] for grp in out if isinstance(grp, list) and len(grp) > 0]
                    else:
                        flat_sqls = out
                    sqls = [str(x).strip().strip('`') for x in flat_sqls if str(x).strip()]
                else:
                    val = str(out).strip()
                    sqls = [val] if val else []

                # Pull interpretations for this example (aligned by batch position)
                # When batched, "examples" contains full lists; we need the matching slice
                try:
                    all_interps = examples.get("interpretations", [])
                    # In batched mode, all_interps is typically a list of lists (one list per example)
                    if isinstance(all_interps, list) and len(all_interps) > 0:
                        if isinstance(all_interps[0], (list, tuple)):
                            # Select the interpretations for the current example by index
                            if ex_idx < len(all_interps):
                                current_interps = list(all_interps[ex_idx])
                            else:
                                current_interps = []
                        else:
                            # If it's a flat list (single example), use as-is
                            current_interps = list(all_interps)
                    else:
                        current_interps = []
                except Exception:
                    current_interps = []

                # Ensure lists and cap to 5
                if not isinstance(current_interps, list):
                    current_interps = []
                # Trim/pad to match sqls length where possible
                max_pairs = 5
                pairs: List[tuple[str, str]] = []
                for idx_pair, sql in enumerate(sqls[:max_pairs]):
                    interp = str(current_interps[idx_pair]).strip() if idx_pair < len(current_interps) else ""
                    pairs.append((interp, sql))
                if not pairs:
                    pairs = [("", "")]

                lines: List[str] = ["<answer>"]
                for j, (interp, sql) in enumerate(pairs, start=1):
                    if interp:
                        lines.append(f"**Interpretation {j}:** {interp}")
                    else:
                        lines.append(f"**Interpretation {j}:**")
                    lines.append("```sql")
                    lines.append(sql)
                    lines.append("```")
                    lines.append("")
                if lines and lines[-1] == "":
                    lines.pop()
                lines.append("</answer>")
                assistant_block = "\n".join(lines)
            elif pf == "extract_interpretations_and_answers_from_xml_answer":
                # Interpretation + plain answer pairs (no SQL code blocks)
                # Expect: outputs are answer strings aligned with interpretations provided in examples["interpretations"]
                if isinstance(out, list):
                    if len(out) > 0 and isinstance(out[0], list):
                        flat_answers = [grp[0] for grp in out if isinstance(grp, list) and len(grp) > 0]
                    else:
                        flat_answers = out
                    answers = [str(x).strip() for x in flat_answers if str(x).strip()]
                else:
                    val = str(out).strip()
                    answers = [val] if val else []

                # Pull interpretations aligned to this example
                try:
                    all_interps = examples.get("interpretations", [])
                    if isinstance(all_interps, list) and len(all_interps) > 0:
                        if isinstance(all_interps[0], (list, tuple)):
                            current_interps = list(all_interps[ex_idx]) if ex_idx < len(all_interps) else []
                        else:
                            current_interps = list(all_interps)
                    else:
                        current_interps = []
                except Exception:
                    current_interps = []

                # Align counts up to 5, pad/truncate as needed
                max_pairs = 5
                pairs: List[tuple[str, str]] = []
                max_len = min(max_pairs, max(len(current_interps), len(answers)))
                for j in range(max_len):
                    interp = str(current_interps[j]).strip() if j < len(current_interps) else ""
                    ans = str(answers[j]).strip() if j < len(answers) else ""
                    pairs.append((interp, ans))
                if not pairs:
                    pairs = [("", "")]

                lines: List[str] = ["<answer>"]
                for j, (interp, ans) in enumerate(pairs, start=1):
                    lines.append(f"**Interpretation {j}:** {interp}".rstrip())
                    if ans:
                        lines.append(ans)
                    lines.append("")
                if lines and lines[-1] == "":
                    lines.pop()
                lines.append("</answer>")
                assistant_block = "\n".join(lines)
            else:
                # Default ambiguous answers: numbered answers inside <answer>
                answers: List[str]
                if isinstance(out, list):
                    if len(out) > 0 and isinstance(out[0], list):
                        # Take the first element from each group, preserving a list of strings
                        flat = [grp[0] for grp in out if isinstance(grp, list) and len(grp) > 0]
                    else:
                        flat = out
                    answers = [str(x).strip() for x in flat if str(x).strip()]
                else:
                    val = str(out).strip() if out is not None else ""
                    answers = [val] if val else []

                if not answers:
                    answers = [""]

                # Cap to max 5 answers and build numbered block with blank lines
                answers = answers[:5]
                lines: List[str] = ["<answer>"]
                for idx, ans in enumerate(answers, start=1):
                    lines.append(f"**Answer {idx}:** {ans}")
                    lines.append("")
                if lines and lines[-1] == "":
                    lines.pop()
                lines.append("</answer>")
                assistant_block = "\n".join(lines)

            completion_msgs = [{"role": "assistant", "content": assistant_block}]

            prompts.append(prompt_msgs)
            completions.append(completion_msgs)

        return {"prompt": prompts, "completion": completions}

    return builder


@hydra.main(version_base=None, config_path=os.getenv("INTENTRL_CONFIG_PATH", "config"), config_name="main")
def main_with_hydra(cfg: DictConfig):
    """Hydra entrypoint: parses config, builds args, and invokes training."""

    # Map Hydra config to our script & training/model configs
    script_args = SFTScriptArguments(
        dataset_type=cfg.dataset.type,
        dataset_dir=cfg.dataset.dir,
        use_modified_db=cfg.dataset.use_modified_db,
        dataset_train_split=cfg.dataset.splits.get("train", "train"),
        dataset_test_split=cfg.dataset.splits.get("test", "test"),
        use_disambiguation=cfg.dataset.instruction_format_settings.use_disambiguation,
        all_correct_outputs=cfg.dataset.processing_options.all_correct_outputs,
        data_filter=cfg.dataset.processing_options.data_filter,
        balance_ambiguous_questions=cfg.dataset.processing_options.balance_ambiguous_questions,
        balance_strategy=cfg.dataset.processing_options.balance_strategy,
        balance_seed=cfg.dataset.processing_options.balance_seed,
        grouping_mode=getattr(cfg.dataset.processing_options, "grouping_mode", None),
        grouping_seed=getattr(cfg.dataset.processing_options, "grouping_seed", None),
        grouping_repeats=getattr(cfg.dataset.processing_options, "grouping_repeats", 1),
        template_name=cfg.mode.template_name,
        max_train_prompt_len=cfg.model.max_train_prompt_len,
        eval_dataset_sample_size=cfg.mode.eval_dataset_sample_size,
    )

    training_args = SFTConfig(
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
        gradient_checkpointing=cfg.mode.gradient_checkpointing,
        gradient_checkpointing_kwargs=cfg.mode.gradient_checkpointing_kwargs,
        output_dir=cfg.mode.output_dir,
        save_strategy=cfg.mode.save_strategy,
        save_steps=cfg.mode.save_steps,
        save_total_limit=cfg.mode.save_total_limit,
        logging_steps=cfg.mode.logging.logging_steps,
        logging_strategy=cfg.mode.logging.logging_strategy,
        logging_first_step=cfg.mode.logging.logging_first_step,
        log_level=cfg.mode.logging.level,
        report_to=cfg.mode.logging.report_to,
        wandb_project=cfg.mode.logging.wandb_project,
        wandb_run_group=cfg.mode.logging.wandb_run_group,
        wandb_run_name=(getattr(cfg, "experiment", {}).get("name", None)),
        system_prompt=cfg.system_prompt.content,
        # chat_template_path=cfg.model.name_or_path,
        seed=cfg.mode.seed,
        do_eval=cfg.mode.do_eval,
        eval_strategy=cfg.mode.eval_strategy,
        eval_steps=cfg.mode.eval_steps,
        overwrite_output_dir=cfg.mode.overwrite_output_dir,
        resume_from_checkpoint=cfg.mode.resume_from_checkpoint,
        train_full_model=cfg.mode.get('train_full_model', False)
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

    # Prepare optional silver config dict to pass through
    try:
        silver_cfg = dict(cfg.mode.silver_interpretations) if hasattr(cfg.mode, "silver_interpretations") else None
    except Exception:
        silver_cfg = None

    # Delegate to core
    main(
        script_args,
        training_args,
        model_args,
        user_prompt_cfg=cfg.user_prompt,
        silver_cfg=silver_cfg,
        dataset_type=cfg.dataset.type,
    )


def main(
    script_args: SFTScriptArguments,
    training_args: SFTConfig,
    model_args: ModelConfig,
    user_prompt_cfg: Optional[dict] = None,
    silver_cfg: Optional[dict] = None,
    dataset_type: Optional[str] = None,
):
    # Seed and logging setup
    transformers.set_seed(training_args.seed)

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

    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Script parameters {script_args}")
    logger.info(f"Training parameters {training_args}")

    if "wandb" in (training_args.report_to or []):
        init_wandb_training(training_args)

    # Load dataset via unified processor
    if not script_args.dataset_type or not script_args.dataset_dir:
        raise ValueError("Training raw mode requires --dataset_type and --dataset_dir")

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
    )

    train_processor = DatasetProcessor(train_config)
    train_entries = train_processor.read_dataset()
    # Attach silver interpretations for training split if requested and dataset is abgcoqa
    try:
        if (dataset_type or script_args.dataset_type) == "abgcoqa" and silver_cfg:
            train_file = silver_cfg.get("train_file")
            if train_file and os.path.exists(train_file):
                with open(train_file, "r", encoding="utf-8") as f:
                    silver_items = json.load(f)
                _attach_silver_interpretations(train_entries, silver_items)
    except Exception as e:
        logger.warning(f"Silver interpretations (train) attach failed: {e}")
    # Ensure unambiguous entries at least have the question as interpretation
    _ensure_unambiguous_have_interpretation(train_entries)
    train_list = train_processor.process_for_training(train_entries, user_prompt_cfg)

    # Evaluation dataset
    eval_list: Optional[List[Dict[str, Any]]] = None
    if training_args.do_eval and script_args.dataset_test_split:
        eval_config = DatasetConfig(
            dataset_type=script_args.dataset_type,
            dataset_dir=script_args.dataset_dir,
            split=script_args.dataset_test_split,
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
        )
        eval_processor = DatasetProcessor(eval_config)
        eval_entries = eval_processor.read_dataset()
        # Attach silver interpretations for eval split if requested and dataset is abgcoqa
        try:
            if (dataset_type or script_args.dataset_type) == "abgcoqa" and silver_cfg:
                # Resolve which file to use based on split alias
                split_name = script_args.dataset_test_split
                silver_file = None
                if split_name in ("val", "validation", "dev"):
                    silver_file = silver_cfg.get("validation_file")
                elif split_name == "train":
                    silver_file = silver_cfg.get("train_file")
                else:
                    silver_file = silver_cfg.get("test_file")
                if silver_file and os.path.exists(silver_file):
                    with open(silver_file, "r", encoding="utf-8") as f:
                        silver_items = json.load(f)
                    _attach_silver_interpretations(eval_entries, silver_items)
        except Exception as e:
            logger.warning(f"Silver interpretations (eval) attach failed: {e}")
        # Ensure unambiguous entries at least have the question as interpretation
        _ensure_unambiguous_have_interpretation(eval_entries)
        eval_list = eval_processor.process_for_training(eval_entries, user_prompt_cfg)

    # Build HuggingFace datasets
    train_dataset = datasets.Dataset.from_list(train_list)
    if training_args.do_eval and eval_list is not None:
        eval_dataset = datasets.Dataset.from_list(eval_list)
    else:
        eval_dataset = None

    # Filter overly long user prompts (character-based)
    if script_args.max_train_prompt_len is not None:
        src_total = len(train_dataset)
        train_dataset = [
            ex
            for ex in train_dataset
            if len((ex.get("instruction") or "") + ("\n" + ex.get("input", "") if ex.get("input") else ""))
            < script_args.max_train_prompt_len
        ]
        clip_total = len(train_dataset)
        print(f"filter train total: {src_total - clip_total} = {src_total} - {clip_total}")
        train_dataset = datasets.Dataset.from_list(train_dataset)

    if training_args.do_eval and eval_dataset is not None and script_args.max_train_prompt_len is not None:
        eval_dataset = [
            ex
            for ex in eval_dataset
            if len((ex.get("instruction") or "") + ("\n" + ex.get("input", "") if ex.get("input") else ""))
            < script_args.max_train_prompt_len
        ]
        eval_dataset = datasets.Dataset.from_list(eval_dataset)

    # Optionally sample eval dataset
    if training_args.do_eval and eval_dataset is not None:
        if script_args.eval_dataset_sample_size is not None and script_args.eval_dataset_sample_size < len(eval_dataset):
            original_size = len(eval_dataset)
            random.seed(training_args.seed)
            eval_dataset = datasets.Dataset.from_list(
                random.sample(list(eval_dataset), script_args.eval_dataset_sample_size)
            )
            print(f"Sampled eval_dataset from {original_size} to {len(eval_dataset)} examples")
        else:
            print(f"Using full eval_dataset: {len(eval_dataset)} examples")

    # Show a sample of the original instruction/input (pre-conversion)
    if len(train_dataset) > 0:
        sample_user = (train_dataset[0].get("instruction") or "") + (
            "\n" + train_dataset[0].get("input", "") if train_dataset[0].get("input") else ""
        )
        print("original_example_user_message[0]")
        print(sample_user)

    # Tokenizer & model
    tokenizer = get_tokenizer(model_args, training_args)
    model = get_model(model_args, training_args)


    if "google/gemma" in model_args.model_name_or_path:
        model.config.eos_token_id = tokenizer.eos_token_id
        model.config.eos_token = tokenizer.eos_token
        training_args.eos_token = tokenizer.eos_token


    # Convert to conversational prompt-completion and apply chat template (completions-only)
    # Detect parse function to decide completion formatting
    parse_fn_name = user_prompt_cfg.get("parse_function")

    to_pc = _to_prompt_completion_examples(training_args.system_prompt, parse_fn_name)
    train_dataset = train_dataset.map(to_pc, batched=True, remove_columns=train_dataset.column_names)
    train_dataset = train_dataset.map(apply_chat_template, batched=False, fn_kwargs={"tokenizer": tokenizer})
    if training_args.do_eval and eval_dataset is not None:
        eval_dataset = eval_dataset.map(to_pc, batched=True, remove_columns=eval_dataset.column_names)
        eval_dataset = eval_dataset.map(apply_chat_template, batched=False, fn_kwargs={"tokenizer": tokenizer})

    # Print one final prompt/completion pair used for training
    try:
        if len(train_dataset) > 0:
            ex = train_dataset[0]
            print("sft_training_prompt[0]")
            print(ex.get("prompt", ""))
            print("sft_training_completion[0]")
            print(ex.get("completion", ""))
    except Exception as e:
        print(f"Sample print error: {e}")

    # Respect train_full_model: when true, disable PEFT by passing peft_config=None
    peft_cfg = None if getattr(training_args, "train_full_model", False) else get_peft_config(model_args)
    print(f"peft_cfg: {peft_cfg}")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer, 
        train_dataset=train_dataset,
        eval_dataset=eval_dataset if training_args.do_eval and training_args.eval_strategy != "no" else None,
        peft_config=peft_cfg,
    )

    # Train
    logger.info("*** Train (SFT) ***")
    checkpoint = training_args.resume_from_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    try:
        trainer.save_state()
    except Exception as e:
        logger.warning(f"save state error: {e}")

    # Save model
    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    # Evaluate
    if training_args.do_eval and eval_dataset is not None:
        logger.info("*** Evaluate ***")
        metrics = trainer.evaluate()
        metrics["eval_samples"] = len(eval_dataset)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main_with_hydra()


