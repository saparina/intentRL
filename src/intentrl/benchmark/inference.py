"""Script to run inference using VLLM with Hydra configuration."""

import os
import json

import hydra
from omegaconf import DictConfig, OmegaConf
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoConfig, AutoProcessor
from vllm.lora.request import LoRARequest
from tqdm import tqdm
import random

from intentrl.utils.file_utils import FileUtils
from intentrl.service.process.dataset_processor import DatasetProcessor, DatasetConfig
from intentrl.utils.prompt_parser import prompt_parser, ParseFunction


@hydra.main(version_base=None, config_path=os.getenv("INTENTRL_CONFIG_PATH", "config"), config_name="main")
def run_inference(cfg: DictConfig):
    """
    Run inference using Hydra configuration.
    Returns the results file path.
    """
    # Get parsing function from user_prompt configuration
    parse_function_name = cfg.user_prompt.parse_function if hasattr(cfg.user_prompt, 'parse_function') else "extract_sql_from_xml_answer"
    
    # Convert string to ParseFunction enum
    try:
        parse_function = ParseFunction(parse_function_name)
    except ValueError:
        print(f"Warning: Unknown parse function '{parse_function_name}', using 'extract_sql_from_xml_answer'")
        parse_function = ParseFunction.EXTRACT_SQL_FROM_XML_ANSWER

    # Step 1: Read dataset using unified processor
    # Determine which split to use (defaults to 'test' for backward compatibility)
    eval_split_key = getattr(cfg.dataset, 'eval_split', 'test')
    actual_split = cfg.dataset.splits.get(eval_split_key, eval_split_key)
    
    if not cfg.dataset.type or not cfg.dataset.dir:
        raise ValueError("Raw mode requires dataset.type and dataset.dir")
    if eval_split_key not in cfg.dataset.splits and eval_split_key not in ['train', 'test', 'validation']:
        raise ValueError(f"Split '{eval_split_key}' not found in dataset.splits. Available splits: {list(cfg.dataset.splits.keys())}")
    
    dataset_config = DatasetConfig(
        dataset_type=cfg.dataset.type,
        dataset_dir=cfg.dataset.dir,
        split=actual_split,
        use_modified_db=bool(cfg.dataset.use_modified_db),
        use_disambiguation=cfg.dataset.instruction_format_settings.use_disambiguation,
        data_filter=cfg.dataset.processing_options.data_filter,
        # For MCQ benchmarks (GPQA / MMLU-Pro) we use few-shot prompts; this field
        # is consumed in DatasetProcessor._build_fewshot_examples.
        fewshot_num=getattr(cfg.mode, "fewshot_num", 0),
    )
    
    processor = DatasetProcessor(dataset_config)
    entries = processor.read_dataset()
    
    # Step 2: Process dataset with prompts using unified processor
    input_dataset = processor.process_for_inference(entries, cfg.user_prompt)

    # Setup LoRA if available
    enable_lora = False
    lora_request = None
    model_path = cfg.mode.pretrained_model_name_or_path
    lora_config_path = os.path.join(model_path, "adapter_config.json")
    if os.path.exists(lora_config_path):
        enable_lora = True
        lora_config = FileUtils.load_json(lora_config_path)
        model_path = lora_config.get("base_model_name_or_path", model_path)
        epoch = 1
        try:
            epoch = int(str(cfg.mode.pretrained_model_name_or_path).split("-")[-1])
        except:
            pass
        lora_request = LoRARequest(f"sft_adapter_{epoch}", epoch, cfg.mode.pretrained_model_name_or_path)
        print(f"use lora: r={lora_config['r']} lora_alpha={lora_config['lora_alpha']}")

    # Setup tokenizer and config
    if "gemma" in model_path:
        base = "google/gemma-3-4b-it"
        tokenizer = AutoTokenizer.from_pretrained(
            base, 
            trust_remote_code=True,
            add_bos=True
        )
        tokenizer.eos_token_id = 106
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(106)

        if "checkpoint" in model_path or "202512" in model_path:
            processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
            processor.save_pretrained(model_path)
            tokenizer.save_pretrained(model_path)

    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True
        )
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    stop_token_ids = config.eos_token_id if hasattr(config, "eos_token_id") else None
    if isinstance(stop_token_ids, int):
        stop_token_ids = [stop_token_ids]

    print("parse_function:", parse_function.value)
    print("n:", cfg.mode.n)
    print("stop_token_ids:", stop_token_ids)

    # Initialize LLM
    if cfg.hardware.gpu.tensor_parallel_size < 4:
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            tensor_parallel_size=cfg.hardware.gpu.tensor_parallel_size,
            seed=cfg.mode.seed,
            gpu_memory_utilization=cfg.hardware.gpu.memory_utilization,
            swap_space=42,
            enforce_eager=True,
            enable_lora=enable_lora,
            max_lora_rank=cfg.hardware.gpu.max_lora_rank,
            disable_custom_all_reduce=True,
            trust_remote_code=True
        )
    elif cfg.hardware.gpu.tensor_parallel_size == 4:
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            tensor_parallel_size=4,
            seed=cfg.mode.seed,
            gpu_memory_utilization=cfg.hardware.gpu.memory_utilization,
            max_model_len=40000,
        )

    sampling_params = SamplingParams(
        max_tokens=30000,
        n=cfg.mode.n,
        stop_token_ids=stop_token_ids,
        seed=cfg.mode.seed
    )

    # Build chat prompts
    chat_prompts = []
    print("len(input_dataset):", len(input_dataset))
    
    for data in input_dataset:
        messages = []
        if len(cfg.system_prompt.content) > 10:
            messages.append({"role": "system", "content": cfg.system_prompt.content})

        messages.append({"role": "user", "content": data["input_seq"]})
        res = tokenizer.apply_chat_template(messages,
                                            add_generation_prompt=True,
                                            tokenize=False)
        chat_prompts.append(res)

    print(f"prompt[0]:")
    print(chat_prompts[0])

    # Generate outputs
    outputs = llm.generate(chat_prompts,
                           sampling_params=sampling_params,
                           lora_request=lora_request)

    print(f"outputs[0]:")
    print(outputs[0].outputs[0].text)

    # Process results
    results = []
    
    for idx, (data, output) in enumerate(tqdm(zip(input_dataset, outputs), total=len(input_dataset), desc="Processing results")):
        responses = [o.text for o in output.outputs]

        # Parse SQLs and answers from model outputs using the prompt parser
        sqls = []
        answers = []
        for response in responses:
            parsed_result = prompt_parser.parse_response(response, parse_function)
            # SQL extraction
            if parsed_result.sql_queries:
                sqls.extend(parsed_result.sql_queries)
            elif parsed_result.answer_block:
                # Fallback: try to extract SQL from answer block
                sql = prompt_parser.extract_sql(response, parse_function)
                if sql:
                    sqls.append(sql)
            # Answer extraction (universal)
            if getattr(parsed_result, "answers", None):
                answers.extend([a for a in parsed_result.answers if isinstance(a, str) and a.strip()])
            elif parsed_result.answer_block:
                # Generic fallback: split answer_block into non-empty lines and filter headers
                for line in parsed_result.answer_block.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    ls = s.lower()
                    if ls.startswith("**interpretation") or ls.startswith("interpretation"):
                        continue
                    answers.append(s)
        
        data["responses"] = responses
        data["pred_sqls"] = sqls
        data["pred_answers"] = answers

        # Extract interpretations from response
        first_response = responses[0] if responses else ""
        parsed = prompt_parser.parse_response(first_response, parse_function)
        data["interpretations"] = getattr(parsed, "interpretations", [])

        # Attach gold answers/SQL from raw dataset entries
        try:
            raw_entry = entries[idx]
            if hasattr(raw_entry, 'outputs') and raw_entry.outputs is not None:
                if isinstance(raw_entry.outputs, list):
                    gold_items = raw_entry.outputs
                else:
                    gold_items = [str(raw_entry.outputs)]
            else:
                gold_items = []
            data["gold_sqls"] = gold_items
            data["gold_answers"] = gold_items
        except Exception:
            data.setdefault("gold_sqls", [])
            data.setdefault("gold_answers", [])
        
        results.append(data)
    
    # Count successfully parsed/predicted examples (non-empty predictions)
    successfully_parsed = 0
    for data in results:
        pred_sqls = data.get("pred_sqls", [])
        pred_answers = data.get("pred_answers", [])
        # Check if at least one prediction is non-empty
        has_sql = any(sql and sql.strip() for sql in pred_sqls) if pred_sqls else False
        has_answer = any(ans and str(ans).strip() for ans in pred_answers) if pred_answers else False
        if has_sql or has_answer:
            successfully_parsed += 1
    
    print(f"\n=== Prediction Summary ===")
    print(f"Successfully parsed/predicted examples: {successfully_parsed}/{len(results)} ({100*successfully_parsed/len(results):.1f}%)")
    print(f"Empty predictions: {len(results) - successfully_parsed}/{len(results)} ({100*(len(results) - successfully_parsed)/len(results):.1f}%)")

    # Save results
    results.sort(key=lambda x: int(x['id']))

    os.makedirs(cfg.mode.output_dir, exist_ok=True)
    os.makedirs(os.path.join(cfg.mode.output_dir, cfg.experiment.name), exist_ok=True)
    output_file = os.path.join(cfg.mode.output_dir, cfg.experiment.name, f"inference_{cfg.mode.output_name}.json")
    FileUtils.dump_json(output_file, results)
    
    # Save configuration alongside results
    config_file = os.path.join(cfg.mode.output_dir, cfg.experiment.name, f"config_inference_{cfg.mode.output_name}.yaml")
    # Use OmegaConf.to_yaml to properly save Hydra config (including defaults and interpolations)
    os.makedirs(os.path.dirname(config_file), exist_ok=True)
    with open(config_file, 'w', encoding='utf-8') as f:
        f.write(OmegaConf.to_yaml(cfg, resolve=True))
    print(f"Configuration saved to: {config_file}")

    # Print sample responses
    random.shuffle(results)
    for i in range(min(3, len(results))):
        if len(results[i]["responses"]) > 0 and len(results[i]["pred_sqls"]) > 0:
            print(f"responses[{i}]:")
            print(results[i]["responses"][0])
            print(f"pred_sqls[{i}]:")
            print(results[i]["pred_sqls"][0])
            if len(results[i]["pred_answers"]) > 0:
                print(f"pred_answers[{i}]:")
                print(results[i]["pred_answers"][0])

    # Report average generation lengths (tokens and characters)
    def _avg(values):
        return (sum(values) / len(values)) if values else 0.0

    def _get_answer_text(parsed_result):
        """Extract answer text from parsed result."""
        if parsed_result.sql_queries:
            return "\n".join(parsed_result.sql_queries)
        elif parsed_result.answer_block:
            return parsed_result.answer_block
        elif parsed_result.answers:
            return "\n".join([a for a in parsed_result.answers if isinstance(a, str) and a.strip()])
        return ""

    def _get_reasoning_text(parsed_result):
        """Extract reasoning text from parsed result."""
        if parsed_result.think_block:
            return parsed_result.think_block
        elif parsed_result.interpretations:
            return "\n".join(parsed_result.interpretations)
        return ""

    token_counts = []
    char_counts = []
    answer_token_counts = []
    reasoning_token_counts = []

    for item in results:
        if item.get("responses") and len(item["responses"]) > 0:
            text = item["responses"][0]
            if text:
                try:
                    token_counts.append(len(tokenizer.encode(text)))
                except Exception:
                    token_counts.append(0)
                char_counts.append(len(text))
                
                # Parse and measure answer/reasoning parts
                try:
                    parsed = prompt_parser.parse_response(text, parse_function)
                    answer_text = _get_answer_text(parsed)
                    reasoning_text = _get_reasoning_text(parsed)
                    
                    if answer_text:
                        answer_token_counts.append(len(tokenizer.encode(answer_text)))
                    if reasoning_text:
                        reasoning_token_counts.append(len(tokenizer.encode(reasoning_text)))
                except Exception:
                    pass

    print("\n=== Generation Lengths ===")
    print(f"Average length: tokens={_avg(token_counts):.2f}, chars={_avg(char_counts):.2f}")
    print(f"  - Answer part: tokens={_avg(answer_token_counts):.2f} (from {len(answer_token_counts)} items)")
    print(f"  - Reasoning part: tokens={_avg(reasoning_token_counts):.2f} (from {len(reasoning_token_counts)} items)")

    return output_file


if __name__ == '__main__':
    # Run inference with Hydra configuration
    run_inference()
