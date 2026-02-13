"""
Reward computation utilities for GRPO training.
Allows computing rewards on datasets without training, using the same setup as training.
"""

import os
import logging
from typing import Dict, List, Any, Callable, TYPE_CHECKING
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm
from omegaconf import DictConfig

from intentrl.service.grpo.configs import GRPOConfig
from trl import ModelConfig
from intentrl.utils.file_utils import FileUtils
from trl.data_utils import is_conversational

if TYPE_CHECKING:
    from intentrl.service.grpo.intent_grpo import GRPOScriptArguments

logger = logging.getLogger(__name__)


def compute_aggregated_stats(rewards_per_func: Dict[str, List[float]]) -> Dict[str, Any]:
    """Compute aggregated statistics for rewards."""
    stats = {}
    for func_name, rewards in rewards_per_func.items():
        if rewards:
            stats[func_name] = {
                "mean": float(np.mean(rewards)),
                "std": float(np.std(rewards)),
                "min": float(np.min(rewards)),
                "max": float(np.max(rewards)),
                "median": float(np.median(rewards)),
                "count": len(rewards),
            }
        else:
            stats[func_name] = {
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "median": 0.0,
                "count": 0,
            }
    return stats


def compute_rewards_only(
    script_args: "GRPOScriptArguments",  # Imported inside to avoid circular import
    training_args: GRPOConfig,
    model_args: ModelConfig,
    dataset_list: List[Dict],
    model: torch.nn.Module,
    tokenizer,
    reward_funcs: List[Callable],
    eval_split_key: str,
    actual_split: str,
):
    """Compute rewards on dataset without training."""
    from peft import PeftModel
    
    print("\n" + "=" * 80)
    print("Reward Computation Mode - Computing Rewards Only")
    print("=" * 80)
    
    # Check for LoRA adapter - use model path from model_args
    model_path = model_args.model_name_or_path
    enable_lora = False
    lora_adapter_path = None
    if os.path.exists(os.path.join(model_path, "adapter_config.json")):
        enable_lora = True
        lora_adapter_path = model_path
        print(f"Found LoRA adapter at {lora_adapter_path}")
        # Note: For vLLM colocate, we'll load the merged model path directly
        # For now, merge and unload if not using vLLM
        if not training_args.use_vllm or training_args.vllm_mode != "colocate":
            print("Merging LoRA adapter...")
            model = PeftModel.from_pretrained(model, lora_adapter_path)
            model = model.merge_and_unload()
            print("LoRA adapter merged and unloaded")
    
    # Initialize vLLM if enabled and in colocate mode
    use_vllm_colocate = training_args.use_vllm and getattr(training_args, 'vllm_mode', 'server') == 'colocate'
    llm = None
    
    if use_vllm_colocate:
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise ImportError("vLLM is not available. Please install it with `pip install vllm`")
        
        print("Initializing vLLM in colocate mode...")
        # Use merged model path if LoRA was used, otherwise use original model path
        vllm_model_path = model_path if enable_lora else model_args.model_name_or_path
        
        vllm_tensor_parallel_size = getattr(training_args, 'vllm_tensor_parallel_size', 1)
        vllm_gpu_memory_utilization = getattr(training_args, 'vllm_gpu_memory_utilization', 0.3)
        max_prompt_length = training_args.max_prompt_length
        max_completion_length = training_args.max_completion_length
        
        # Check if we're in a distributed environment (for training, RANK is set)
        # For single GPU reward computation, we don't use distributed_executor_backend
        is_distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
        
        llm_kwargs = {
            "model": vllm_model_path,
            "tensor_parallel_size": vllm_tensor_parallel_size,
            "gpu_memory_utilization": vllm_gpu_memory_utilization,
            "max_num_seqs": training_args.per_device_train_batch_size * vllm_tensor_parallel_size,
            "max_model_len": max_prompt_length + max_completion_length,
            "seed": training_args.seed,
            "max_num_batched_tokens": 4096,
        }
        
        # Only use distributed_executor_backend if we're in a distributed environment
        if is_distributed:
            llm_kwargs["distributed_executor_backend"] = "external_launcher"
            print(f"Using distributed executor backend (RANK={os.environ.get('RANK')}, WORLD_SIZE={os.environ.get('WORLD_SIZE')})")
        else:
            print("Using default executor backend (single GPU)")
        
        llm = LLM(**llm_kwargs)
        print("vLLM initialized successfully")
    else:
        model.eval()
        device = next(model.parameters()).device
    
    # Get reward weights
    reward_weights = training_args.reward_weights
    if reward_weights is None:
        reward_weights = [1.0] * len(reward_funcs)
    elif len(reward_weights) != len(reward_funcs):
        logger.warning(f"Reward weights length ({len(reward_weights)}) doesn't match reward functions ({len(reward_funcs)}), using equal weights")
        reward_weights = [1.0] * len(reward_funcs)
    
    # Generate completions and compute rewards
    print("\nGenerating Completions and Computing Rewards...")
    results = []
    rewards_per_func = defaultdict(list)
    
    num_generations = training_args.num_generations
    
    if use_vllm_colocate:
        # Prepare vLLM sampling parameters
        sampling_params = SamplingParams(
            n=num_generations,
            temperature=1.0,
            top_p=1.0,
            top_k=0,  # Disable top_k when top_p=1.0
            max_tokens=training_args.max_completion_length,
            logprobs=0,  # Enable logprobs for sampled tokens only
        )
        
        # Process in batches for efficiency
        batch_size = training_args.per_device_train_batch_size
        for batch_start in tqdm(range(0, len(dataset_list), batch_size), desc="Processing batches"):
            batch_examples = dataset_list[batch_start:batch_start + batch_size]
            batch_prompts = [ex['prompt'] for ex in batch_examples]
            batch_ground_truths = [ex['ground_truth'] for ex in batch_examples]
            
            # Check if prompts are conversational
            is_conv = is_conversational({"prompt": batch_prompts[0]}) if batch_prompts else False
            
            # Generate using vLLM
            if getattr(training_args, 'vllm_enable_sleep_mode', False):
                torch.cuda.empty_cache()
                llm.wake_up(tags=["kv_cache"])
            
            try:
                if is_conv:
                    all_outputs = llm.chat(
                        batch_prompts,
                        sampling_params=sampling_params,
                        use_tqdm=False,
                    )
                else:
                    all_outputs = llm.generate(
                        batch_prompts,
                        sampling_params=sampling_params,
                        use_tqdm=False,
                    )
            finally:
                if getattr(training_args, 'vllm_enable_sleep_mode', False):
                    llm.sleep(level=2)
            
            # Process outputs
            for example_idx, (example, ground_truth) in enumerate(zip(batch_examples, batch_ground_truths)):
                prompt = example['prompt']
                
                if is_conv:
                    # For conversational, each output has multiple outputs (one per generation)
                    outputs = all_outputs[example_idx]
                    if hasattr(outputs, 'outputs'):
                        # Multiple generations per prompt
                        completion_texts = [output.text for output in outputs.outputs]
                        completion_ids_list = [output.token_ids for output in outputs.outputs]
                    else:
                        # Single output
                        completion_texts = [outputs.text] if hasattr(outputs, 'text') else [str(outputs)]
                        completion_ids_list = [[outputs.token_ids]] if hasattr(outputs, 'token_ids') else [[]]
                else:
                    # For non-conversational, extract from outputs
                    outputs = all_outputs[example_idx]
                    if hasattr(outputs, 'outputs'):
                        completion_texts = [output.text for output in outputs.outputs]
                        completion_ids_list = [output.token_ids for output in outputs.outputs]
                    else:
                        completion_texts = [outputs.text] if hasattr(outputs, 'text') else [str(outputs)]
                        completion_ids_list = [[outputs.token_ids]] if hasattr(outputs, 'token_ids') else [[]]
                
                # Compute rewards for each completion
                sample_rewards = []
                for completion_idx, (completion_text, completion_ids) in enumerate(zip(completion_texts, completion_ids_list)):
                    completion_rewards = {}
                    total_reward = 0.0
                    
                    reward_kwargs = {
                        'ground_truth': [ground_truth],
                        'prompts': [prompt],
                        'trainer_state': None,
                    }
                    
                    for func_idx, reward_func in enumerate(reward_funcs):
                        try:
                            func_rewards = reward_func(completions=[completion_text], **reward_kwargs)
                            if func_rewards is None:
                                reward_value = 0.0
                            elif isinstance(func_rewards, (list, tuple)) and len(func_rewards) > 0:
                                reward_value = float(func_rewards[0])
                            else:
                                reward_value = float(func_rewards) if isinstance(func_rewards, (int, float)) else 0.0
                            
                            func_name = script_args.reward_funcs[func_idx]
                            completion_rewards[func_name] = reward_value
                            total_reward += reward_value * reward_weights[func_idx]
                            rewards_per_func[func_name].append(reward_value)
                        except Exception as e:
                            logger.warning(f"Error computing reward {script_args.reward_funcs[func_idx]} for sample {batch_start + example_idx}, completion {completion_idx}: {e}")
                            completion_rewards[script_args.reward_funcs[func_idx]] = 0.0
                            rewards_per_func[script_args.reward_funcs[func_idx]].append(0.0)
                    
                    completion_rewards['total_weighted'] = total_reward
                    sample_rewards.append({
                        'completion': completion_text,
                        'completion_ids': completion_ids,
                        'rewards': completion_rewards,
                    })
                
                results.append({
                    'id': batch_start + example_idx,
                    'prompt': prompt,
                    'ground_truth': ground_truth,
                    'completions': sample_rewards,
                })
    else:
        # Regular generation path (non-vLLM)
        # Prepare generation parameters - pass directly to avoid model config override warnings
        generation_kwargs = {
            "max_new_tokens": training_args.max_completion_length,
            "num_return_sequences": training_args.num_generations,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "do_sample": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,  # Disable top_k when top_p=1.0 (sample from all tokens)
        }
        
        # Add bos_token_id if available
        if hasattr(tokenizer, 'bos_token_id') and tokenizer.bos_token_id is not None:
            generation_kwargs["bos_token_id"] = tokenizer.bos_token_id
        elif hasattr(model, 'config') and hasattr(model.config, 'bos_token_id'):
            generation_kwargs["bos_token_id"] = model.config.bos_token_id
        
        with torch.no_grad():
            for idx, example in enumerate(tqdm(dataset_list, desc="Processing examples")):
                prompt = example['prompt']
                ground_truth = example['ground_truth']
                
                # Format prompt using tokenizer's chat template
                prompt_text = tokenizer.apply_chat_template(
                    prompt, tokenize=False, add_generation_prompt=True
                )
                
                # Tokenize and generate
                prompt_inputs = tokenizer(
                    prompt_text, return_tensors="pt", truncation=True,
                    max_length=training_args.max_prompt_length
                )
                prompt_inputs = {k: v.to(device) for k, v in prompt_inputs.items()}
                
                # Pass generation parameters directly to avoid model config override warnings
                generated_outputs = model.generate(**prompt_inputs, **generation_kwargs)
                
                # Extract completions
                prompt_length = prompt_inputs['input_ids'].shape[1]
                completion_ids_list = []
                completions_text = []
                
                outputs_list = [generated_outputs] if generated_outputs.dim() == 1 else generated_outputs
                for output in outputs_list:
                    completion_ids = output[prompt_length:].cpu().tolist()
                    if tokenizer.eos_token_id in completion_ids:
                        eos_idx = completion_ids.index(tokenizer.eos_token_id)
                        completion_ids = completion_ids[:eos_idx]
                    completion_ids_list.append(completion_ids)
                    completions_text.append(tokenizer.decode(completion_ids, skip_special_tokens=True))
                
                # Compute rewards for each completion
                sample_rewards = []
                for completion_idx, (completion_text, completion_ids) in enumerate(zip(completions_text, completion_ids_list)):
                    completion_rewards = {}
                    total_reward = 0.0
                    
                    reward_kwargs = {
                        'ground_truth': [ground_truth],
                        'prompts': [prompt],
                        'trainer_state': None,
                    }
                    
                    for func_idx, reward_func in enumerate(reward_funcs):
                        try:
                            func_rewards = reward_func(completions=[completion_text], **reward_kwargs)
                            if func_rewards is None:
                                reward_value = 0.0
                            elif isinstance(func_rewards, (list, tuple)) and len(func_rewards) > 0:
                                reward_value = float(func_rewards[0])
                            else:
                                reward_value = float(func_rewards) if isinstance(func_rewards, (int, float)) else 0.0
                            
                            func_name = script_args.reward_funcs[func_idx]
                            completion_rewards[func_name] = reward_value
                            total_reward += reward_value * reward_weights[func_idx]
                            rewards_per_func[func_name].append(reward_value)
                        except Exception as e:
                            logger.warning(f"Error computing reward {script_args.reward_funcs[func_idx]} for sample {idx}, completion {completion_idx}: {e}")
                            completion_rewards[script_args.reward_funcs[func_idx]] = 0.0
                            rewards_per_func[script_args.reward_funcs[func_idx]].append(0.0)
                    
                    completion_rewards['total_weighted'] = total_reward
                    sample_rewards.append({
                        'completion': completion_text,
                        'completion_ids': completion_ids,
                        'rewards': completion_rewards,
                    })
                
                results.append({
                    'id': idx,
                    'prompt': prompt,
                    'ground_truth': ground_truth,
                    'completions': sample_rewards,
                })
            
            # Compute rewards for each completion
            sample_rewards = []
            for completion_idx, (completion_text, completion_ids) in enumerate(zip(completions_text, completion_ids_list)):
                completion_rewards = {}
                total_reward = 0.0
                
                reward_kwargs = {
                    'ground_truth': [ground_truth],
                    'prompts': [prompt],
                    'trainer_state': None,
                }
                
                for func_idx, reward_func in enumerate(reward_funcs):
                    try:
                        func_rewards = reward_func(completions=[completion_text], **reward_kwargs)
                        if func_rewards is None:
                            reward_value = 0.0
                        elif isinstance(func_rewards, (list, tuple)) and len(func_rewards) > 0:
                            reward_value = float(func_rewards[0])
                        else:
                            reward_value = float(func_rewards) if isinstance(func_rewards, (int, float)) else 0.0
                        
                        func_name = script_args.reward_funcs[func_idx]
                        completion_rewards[func_name] = reward_value
                        total_reward += reward_value * reward_weights[func_idx]
                        rewards_per_func[func_name].append(reward_value)
                    except Exception as e:
                        logger.warning(f"Error computing reward {script_args.reward_funcs[func_idx]} for sample {idx}, completion {completion_idx}: {e}")
                        completion_rewards[script_args.reward_funcs[func_idx]] = 0.0
                        rewards_per_func[script_args.reward_funcs[func_idx]].append(0.0)
                
                completion_rewards['total_weighted'] = total_reward
                sample_rewards.append({
                    'completion': completion_text,
                    'completion_ids': completion_ids,
                    'rewards': completion_rewards,
                })
            
            results.append({
                'id': idx,
                'prompt': prompt,
                'ground_truth': ground_truth,
                'completions': sample_rewards,
            })
    
    # Compute stats and save
    stats = compute_aggregated_stats(rewards_per_func)
    
    print("\nReward Statistics:")
    for func_name, func_stats in stats.items():
        print(f"{func_name}: mean={func_stats['mean']:.4f}, std={func_stats['std']:.4f}, count={func_stats['count']}")
    
    # Save results
    output_dir = training_args.output_dir
    output_name = getattr(training_args, 'output_name', 'rewards')
    experiment_name = getattr(training_args, 'wandb_run_name', 'default')
    if experiment_name and '_' in experiment_name:
        # Extract experiment name from wandb_run_name (format: "name_YYYYMMDD_HHMMSS")
        experiment_name = experiment_name.split('_')[0]
    
    os.makedirs(output_dir, exist_ok=True)
    output_subdir = os.path.join(output_dir, experiment_name)
    os.makedirs(output_subdir, exist_ok=True)
    
    detailed_file = os.path.join(output_subdir, f"rewards_{eval_split_key}_{output_name}.json")
    FileUtils.dump_json(detailed_file, results)
    print(f"\nSaved detailed results to: {detailed_file}")
    
    stats_file = os.path.join(output_subdir, f"rewards_{eval_split_key}_{output_name}_stats.json")
    FileUtils.dump_json(stats_file, stats)
    print(f"Saved aggregated statistics to: {stats_file}")
    
    print(f"\nReward Computation Completed! Processed {len(results)} examples")
    print(f"Split: {eval_split_key} -> {actual_split}")

