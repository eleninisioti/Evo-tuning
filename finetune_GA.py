# -*- coding: utf-8 -*-
"""
GA training with parallel evaluation across multiple GPUs.
Uses persistent worker processes - models are loaded ONCE at startup.
"""

import argparse
import os
import torch
import torch.multiprocessing as mp
import re
import gc
import random
import numpy as np
import pandas as pd
from datasets import load_dataset, Dataset
import sys
import time
import queue
import sys
sys.path.append(".")

# =============================
# ARGUMENTS
# =============================

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="gsm8k",
                    choices=["dapo_math", "gsm8k", "countdown"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--population_size", type=int, default=128)
parser.add_argument("--generations", type=int, default=500)
parser.add_argument("--elite_ratio", type=float, default=0.1)  # 10% elites - more exploration
parser.add_argument("--sigma", type=float, default=0.01)  # Larger mutation for 60M params
parser.add_argument("--sigma_min", type=float, default=0.001)  # Minimum sigma for adaptive
parser.add_argument("--sigma_max", type=float, default=0.1)  # Maximum sigma for adaptive
parser.add_argument("--sigma_adapt_rate", type=float, default=1.5)  # How fast sigma adapts
parser.add_argument("--tournament_size", type=int, default=3)  # Tournament selection size
parser.add_argument("--samples_per_eval", type=int, default=100)
parser.add_argument("--num_samples_per_gen", type=int, default=50)  # More samples = less noisy fitness
parser.add_argument("--sft_subset", type=int, default=0)
parser.add_argument("--lora_size", type=int, default=16)
parser.add_argument("--output_dir", type=str, default="projects/ga")
parser.add_argument("--num_gpus", type=int, default=8,
                    help="Number of GPUs to use for parallel evaluation")
args = parser.parse_args()


args.output_dir = "projects/ga_pop_size" + str(args.population_size) + "_gen" + str(args.generations) + "_" + args.task + "elite" + str(int(args.elite_ratio * 100)) + "_sigma" + str(args.sigma) + "_seed" + str(args.seed)

# =============================
# SHARED CONSTANTS
# =============================

reasoning_start = "<start_working_out>"
reasoning_end = "<end_working_out>"
solution_start = "<SOLUTION>"
solution_end = "</SOLUTION>"

SYSTEM_PROMPTS = {
    "gsm8k": f"""Solve the math problem.
Show reasoning between {reasoning_start} and {reasoning_end}.
Give answer between {solution_start}{solution_end}""",
    "dapo_math": f"""Solve the problem.
Show reasoning between {reasoning_start} and {reasoning_end}.
Give answer between {solution_start}{solution_end}""",
    "countdown": f"""Reach the target using the numbers.
Show reasoning between {reasoning_start} and {reasoning_end}.
Give expression between {solution_start}{solution_end}""",
}

# =============================
# WORKER PROCESS
# =============================

def worker_process(gpu_id, task_queue, result_queue, task, seed, lora_rank, shared_population, lora_keys):
    """
    Persistent worker that loads model once and evaluates individuals on demand.
    Uses shared memory for LoRA weights - no serialization overhead.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    # Import after setting CUDA_VISIBLE_DEVICES
    from unsloth import FastLanguageModel
    from vllm import SamplingParams
    
    random.seed(seed + gpu_id)
    np.random.seed(seed + gpu_id)
    torch.manual_seed(seed + gpu_id)
    
    max_seq_length = 2048
    
    print(f"[Worker {gpu_id}] Loading model...")
    sys.stdout.flush()
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-4B-Base",
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=lora_rank,
        gpu_memory_utilization=0.6,
        enable_prefix_caching=False,
    )
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=lora_rank * 2,
        use_gradient_checkpointing="unsloth",
    )
    
    system_prompt = SYSTEM_PROMPTS[task]
    
    tokenizer.chat_template = (
        "{% if messages[0]['role'] == 'system' %}"
        "{{ messages[0]['content'] + eos_token }}"
        "{% set loop_messages = messages[1:] %}"
        "{% else %}"
        "{{ '" + system_prompt + "' + eos_token }}"
        "{% set loop_messages = messages %}"
        "{% endif %}"
        "{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}"
        "{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}"
        "{{ message['content'] + eos_token }}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '" + reasoning_start + "' }}{% endif %}"
    )
    
    # Compile regex patterns
    solution_end_regex = r"</SOLUTION>[\s]{0,}(?:" + re.escape(tokenizer.eos_token) + ")?"
    match_format = re.compile(
        rf"{reasoning_end}.*?{solution_start}(.+?){solution_end_regex}",
        flags=re.DOTALL,
    )
    match_numbers = re.compile(
        solution_start + r".*?([-]?[\d\.\,]+)",
        flags=re.DOTALL,
    )
    
    def load_lora_from_shared(model, ind_id):
        """Load LoRA weights from shared memory (flattened) into model."""
        flat_tensor = shared_population[ind_id]
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in lora_keys:
                    # lora_keys here is actually lora_key_info passed from main
                    start_idx, shape, numel = lora_keys[name]
                    param.copy_(flat_tensor[start_idx:start_idx + numel].view(shape).to(param.device))
    
    def compute_grpo_reward(response: str, true_answer: str):
        total = 0.0
        if match_format.search(response) is not None:
            total += 3.0
        approx = 0.0
        approx += 0.5 if response.count(reasoning_end) == 1 else -1.0
        approx += 0.5 if response.count(solution_start) == 1 else -1.0
        approx += 0.5 if response.count(solution_end) == 1 else -1.0
        total += approx
        
        guess = None
        m = match_format.search(response)
        if m:
            guess = m.group(1)
        
        if guess is None:
            total += -2.0
        else:
            if guess == true_answer:
                total += 5.0
            elif guess.strip() == true_answer.strip():
                total += 3.5
            else:
                try:
                    ratio = float(guess) / float(true_answer)
                    if 0.9 <= ratio <= 1.1:
                        total += 2.0
                    elif 0.8 <= ratio <= 1.2:
                        total += 1.5
                    else:
                        total += -2.5
                except:
                    total += -4.5
        
        mnum = match_numbers.search(response)
        if mnum is None:
            total += -2.5
        else:
            try:
                true_val = float(true_answer.strip())
                guess_val = float(mnum.group(1).replace(",", ""))
                total += 3.5 if guess_val == true_val else -1.5
            except:
                total += 0.0
        
        return total
    
    sp = SamplingParams(
        temperature=0.7,
        top_p=0.95,
        max_tokens=1024,
        stop=[tokenizer.eos_token],
    )
    
    print(f"[Worker {gpu_id}] Ready!")
    sys.stdout.flush()
    
    # Signal ready
    result_queue.put(("ready", gpu_id, None))
    
    # Main loop - process tasks until shutdown
    while True:
        try:
            task_data = task_queue.get(timeout=60)
        except queue.Empty:
            continue
        
        if task_data is None:  # Shutdown signal
            print(f"[Worker {gpu_id}] Shutting down")
            break
        
        ind_id, prompts, answers = task_data  # No more lora_state - read from shared memory
        
        # Load LoRA weights from shared memory
        load_lora_from_shared(model, ind_id)
        
        # Shuffle prompts with ind_id seed to ensure unique order per individual (defeats vLLM caching)
        local_rng = random.Random(ind_id)
        combined = list(zip(prompts, answers))
        local_rng.shuffle(combined)
        shuffled_prompts, shuffled_answers = zip(*combined) if combined else ([], [])
        shuffled_prompts = list(shuffled_prompts)
        shuffled_answers = list(shuffled_answers)
        
        # Generate
        with torch.no_grad():
            outputs = model.fast_generate(shuffled_prompts, sp)
        
        # Score
        scores = []
        for out, gt in zip(outputs, shuffled_answers):
            text = out.outputs[0].text
            score = compute_grpo_reward(text, gt)
            scores.append(score)
        
        fitness = float(np.mean(scores))
        result_queue.put(("result", ind_id, fitness))
        
        gc.collect()
        torch.cuda.empty_cache()


# =============================
# MAIN PROCESS
# =============================

def main():
    mp.set_start_method('spawn', force=True)
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    output_dir = args.output_dir or f"outputs_parallel_ga_{args.task}"
    os.makedirs(output_dir, exist_ok=True)
    
    # =============================
    # LOAD MODEL FOR SFT (before starting workers)
    # =============================
    print("Loading model on GPU 0 for SFT pre-training...")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from unsloth import FastLanguageModel
    from vllm import SamplingParams
    
    lora_rank = args.lora_size
    system_prompt = SYSTEM_PROMPTS[args.task]
    
    sft_model, sft_tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-4B-Base",
        max_seq_length=2048,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=lora_rank,
        gpu_memory_utilization=0.8,
    )
    sft_model = FastLanguageModel.get_peft_model(
        sft_model,
        r=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_rank * 2,
        use_gradient_checkpointing="unsloth",
    )
    
    sft_tokenizer.chat_template = (
        "{% if messages[0]['role'] == 'system' %}"
        "{{ messages[0]['content'] + eos_token }}"
        "{% set loop_messages = messages[1:] %}"
        "{% else %}"
        "{{ '" + system_prompt + "' + eos_token }}"
        "{% set loop_messages = messages %}"
        "{% endif %}"
        "{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}"
        "{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}"
        "{{ message['content'] + eos_token }}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '" + reasoning_start + "' }}{% endif %}"
    )
    
    # Load dataset first (needed for SFT)
    # Load dataset in main process
    
    if args.task == "gsm8k":
        dataset = load_dataset("openai/gsm8k", "main", split="train")
        dataset = dataset.map(lambda x: {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": x["question"]},
            ],
            "answer": x["answer"].split("####")[-1].strip(),
        })
    elif args.task == "dapo_math":
        dataset = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train")
        dataset = dataset.map(lambda x: {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": x["prompt"]},
            ],
            "answer": x["solution"],
        })
    else:  # countdown
        data = []
        for _ in range(5000):
            nums = random.sample(range(1, 11), 6)
            a, b = random.sample(nums, 2)
            target = a * b
            data.append({
                "prompt": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Target: {target}\nNumbers: {nums}"},
                ],
                "answer": str(target),
            })
        dataset = Dataset.from_list(data)
    
    print(f"Dataset size: {len(dataset)}")
    
    # =============================
    # SFT PRE-TRAINING
    # =============================
    print("\n" + "=" * 60)
    print("SFT PRE-TRAINING")
    print("=" * 60)
    
    def build_sft_dataset():
        rows = []
        for x in dataset:
            gen = reasoning_start + reasoning_end + solution_start + x["answer"] + solution_end
            rows.append({
                "text": sft_tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": x["prompt"][1]["content"]},
                        {"role": "assistant", "content": gen},
                    ],
                    tokenize=False,
                )
            })
        df = pd.DataFrame(rows)
        if args.sft_subset and len(df) > args.sft_subset:
            df = df.sample(args.sft_subset, random_state=args.seed)
        return Dataset.from_pandas(df)
    
    from trl import SFTTrainer, SFTConfig
    
    sft_dataset = build_sft_dataset()
    
    sft_trainer = SFTTrainer(
        model=sft_model,
        tokenizer=sft_tokenizer,
        train_dataset=sft_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=16,
            num_train_epochs=2,
            learning_rate=2e-4,
            logging_steps=10,
            optim="adamw_8bit",
            output_dir=f"{output_dir}_sft",
        ),
    )
    sft_trainer.train()
    
    del sft_dataset, sft_trainer
    gc.collect()
    torch.cuda.empty_cache()
    
    # =============================
    # PRE-GA EVALUATION
    # =============================
    print("\n" + "=" * 60)
    print(f"EVALUATION AFTER SFT (BEFORE GA) — {args.task.upper()}")
    print("=" * 60)
    
    # Compile regex for evaluation
    solution_end_regex = r"</SOLUTION>[\s]{0,}(?:" + re.escape(sft_tokenizer.eos_token) + ")?"
    match_format = re.compile(
        rf"{reasoning_end}.*?{solution_start}(.+?){solution_end_regex}",
        flags=re.DOTALL,
    )
    match_numbers = re.compile(
        solution_start + r".*?([-]?[\d\.\,]+)",
        flags=re.DOTALL,
    )
    
    def evaluate_with_lora(model, tokenizer, dataset, name="eval", max_samples=100):
        eval_sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.95,
            max_tokens=2048,
            stop=[tokenizer.eos_token],
        )
        
        rng = random.Random(args.seed)
        indices = rng.sample(range(len(dataset)), min(max_samples, len(dataset)))
        
        correct = 0
        format_correct = 0
        
        os.makedirs(output_dir, exist_ok=True)
        qa_path = os.path.join(output_dir, f"{name}_qa.txt")
        
        with open(qa_path, "w", encoding="utf-8") as f:
            for idx in indices:
                sample = dataset[idx]
                text = tokenizer.apply_chat_template(
                    sample["prompt"],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                
                out = model.fast_generate(
                    [text],
                    sampling_params=eval_sampling_params,
                )[0].outputs[0].text
                
                is_format = False
                is_correct = False
                
                m = match_format.search(out)
                if m:
                    is_format = True
                    m2 = match_numbers.search(out)
                    if m2:
                        try:
                            if float(m2.group(1).replace(",", "")) == float(sample["answer"]):
                                is_correct = True
                        except:
                            pass
                
                if is_format:
                    format_correct += 1
                if is_correct:
                    correct += 1
                
                f.write(f"=== SAMPLE {idx} ===\n")
                f.write("QUESTION:\n")
                f.write(sample["prompt"][-1]["content"] + "\n\n")
                f.write("MODEL OUTPUT:\n")
                f.write(out + "\n\n")
                f.write(f"GROUND TRUTH: {sample['answer']}\n")
                f.write(f"FORMAT_CORRECT: {is_format}\n")
                f.write(f"CORRECT: {is_correct}\n\n")
        
        total = len(indices)
        results = {
            "accuracy": correct / total,
            "format_rate": format_correct / total,
            "correct": correct,
            "format_correct": format_correct,
            "total": total,
        }
        
        print(f"\n{name.upper()} RESULTS")
        print(f"Accuracy: {results['accuracy']:.2%} ({correct}/{total})")
        print(f"Format Rate: {results['format_rate']:.2%} ({format_correct}/{total})")
        
        return results
    

    
    
    
    
    # Extract base LoRA after SFT
    base_lora = {
        k: v.detach().clone().cpu()
        for k, v in sft_model.state_dict().items()
        if "lora_" in k
    }
    print(f"LoRA structure: {len(base_lora)} tensors")
    
    # Free SFT model COMPLETELY before starting workers
    del sft_model, sft_tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    # Force unload vllm to avoid conflicts
    for mod_name in list(sys.modules.keys()):
        if 'vllm' in mod_name or 'unsloth' in mod_name:
            del sys.modules[mod_name]
    gc.collect()
    
    # Clear CUDA_VISIBLE_DEVICES so workers can set their own
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        del os.environ["CUDA_VISIBLE_DEVICES"]
    
    # Initialize wandb
    import wandb
    wandb.init(
        project="unsloth-ga-parallel",
        name=f"GA_{args.task}_seed{args.seed}_gpus{args.num_gpus}",
        config=vars(args),
    )
    
    # =============================
    # CREATE SHARED MEMORY FOR POPULATION (FLATTENED)
    # =============================
    pop_size = args.population_size
    
    # Create mapping from tensor names to (start_idx, shape) for flattened storage
    lora_keys_sorted = sorted(base_lora.keys())
    lora_key_info = {}  # key -> (start_idx, shape, numel)
    total_params = 0
    for key in lora_keys_sorted:
        shape = base_lora[key].shape
        numel = base_lora[key].numel()
        lora_key_info[key] = (total_params, shape, numel)
        total_params += numel
    
    print(f"LoRA total params: {total_params:,} ({total_params * 4 / 1e6:.1f} MB per individual)")
    print(f"Population memory: {pop_size * total_params * 4 / 1e9:.2f} GB")
    
    # Create ONE shared tensor per individual (flattened)
    # This uses pop_size shared memory segments instead of pop_size * num_keys
    print(f"Creating shared memory for {pop_size} individuals (flattened)...")
    shared_population = []
    for ind_id in range(pop_size):
        # Single flattened tensor for all LoRA params
        flat_tensor = torch.zeros(total_params, dtype=torch.float32).share_memory_()
        shared_population.append(flat_tensor)
    
    # Also keep lora_keys for backward compatibility (maps to indices)
    lora_keys = {k: i for i, k in enumerate(lora_keys_sorted)}
    
    print(f"Shared memory created: {len(shared_population)} individuals x 1 flattened tensor each")
    print(f"Total shared memory segments: {pop_size} (was {pop_size * len(lora_keys)})")
    
    # Create worker queues
    task_queues = [mp.Queue() for _ in range(args.num_gpus)]
    result_queue = mp.Queue()
    
    # Start workers - pass shared memory references
    print(f"Starting {args.num_gpus} worker processes...")
    workers = []
    for gpu_id in range(args.num_gpus):
        p = mp.Process(
            target=worker_process,
            args=(gpu_id, task_queues[gpu_id], result_queue, args.task, args.seed, 
                  args.lora_size, shared_population, lora_key_info)  # Pass lora_key_info for flattened access
        )
        p.start()
        workers.append(p)
    
    # Wait for all workers to be ready
    ready_count = 0
    while ready_count < args.num_gpus:
        msg_type, gpu_id, _ = result_queue.get()
        if msg_type == "ready":
            ready_count += 1
            print(f"Worker {gpu_id} ready ({ready_count}/{args.num_gpus})")
    
    print("All workers ready!")
    
    # We need a tokenizer for chat template - load a minimal one
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen3-4B-Base")
    tokenizer.chat_template = (
        "{% if messages[0]['role'] == 'system' %}"
        "{{ messages[0]['content'] + eos_token }}"
        "{% set loop_messages = messages[1:] %}"
        "{% else %}"
        "{{ '" + system_prompt + "' + eos_token }}"
        "{% set loop_messages = messages %}"
        "{% endif %}"
        "{% for message in loop_messages %}"
        "{% if message['role'] == 'user' %}"
        "{{ message['content'] }}"
        "{% elif message['role'] == 'assistant' %}"
        "{{ message['content'] + eos_token }}"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '" + reasoning_start + "' }}{% endif %}"
    )
    
    # =============================
    # GA FUNCTIONS (using shared memory)
    # =============================
    
    def copy_to_shared(ind_id, lora_dict):
        """Copy LoRA state dict to shared memory (flattened) for given individual."""
        flat_tensor = shared_population[ind_id]
        for key, (start_idx, shape, numel) in lora_key_info.items():
            flat_tensor[start_idx:start_idx + numel].copy_(lora_dict[key].view(-1))
    
    def get_from_shared(ind_id):
        """Get LoRA state dict from shared memory (flattened)."""
        flat_tensor = shared_population[ind_id]
        return {
            key: flat_tensor[start_idx:start_idx + numel].clone().view(shape)
            for key, (start_idx, shape, numel) in lora_key_info.items()
        }
    
    def mutate_shared(ind_id, base_dict, sigma):
        """Mutate base_dict and store directly in shared memory (flattened)."""
        flat_tensor = shared_population[ind_id]
        for key, (start_idx, shape, numel) in lora_key_info.items():
            noise = torch.randn(numel) * sigma
            flat_tensor[start_idx:start_idx + numel].copy_(base_dict[key].view(-1) + noise)
    
    def crossover_to_shared(ind_id, a_dict, b_dict):
        """Crossover two individuals and store directly in shared memory (flattened).
        Uses random interpolation per-layer for more diversity."""
        flat_tensor = shared_population[ind_id]
        for key, (start_idx, shape, numel) in lora_key_info.items():
            # Random interpolation weight per layer (not always 0.5)
            alpha = random.random()
            blended = alpha * a_dict[key].view(-1) + (1 - alpha) * b_dict[key].view(-1)
            flat_tensor[start_idx:start_idx + numel].copy_(blended)
    
    # Initialize population in shared memory
    elite_n = max(1, int(pop_size * args.elite_ratio))
    
    # First individual is base (unmutated)
    copy_to_shared(0, base_lora)
    # Rest are mutated with same sigma as ongoing evolution (was 1.0, now args.sigma * 10 for initial diversity)
    init_sigma = args.sigma * 10  # 10x normal sigma for initial population diversity
    for i in range(1, pop_size):
        mutate_shared(i, base_lora, init_sigma)
    
    print(f"Initialized population: 1 base + {pop_size-1} mutated (init_sigma={init_sigma})")
    
    best_fitness = -1e9
    best_lora = {k: v.clone() for k, v in base_lora.items()}
    
    # Adaptive sigma state
    current_sigma = args.sigma
    stagnation_count = 0
    prev_best_fitness = -1e9
    
    # =============================
    # HELPER FUNCTIONS
    # =============================
    
    def compute_centered_ranks(fitnesses):
        """Fitness shaping: convert raw fitness to centered ranks (OpenAI ES style).
        Returns values in roughly [-0.5, 0.5] based on rank, ignoring magnitude."""
        n = len(fitnesses)
        ranks = np.zeros(n)
        sorted_indices = np.argsort(fitnesses)
        for rank, idx in enumerate(sorted_indices):
            ranks[idx] = rank
        # Center and normalize to [-0.5, 0.5]
        centered = (ranks / (n - 1)) - 0.5
        return centered
    
    def tournament_select(population_dicts, shaped_fitness, k=3):
        """Select one parent via tournament selection.
        Uses shaped fitness (ranks) for selection."""
        n = len(population_dicts)
        contestants = random.sample(range(n), min(k, n))
        best = max(contestants, key=lambda i: shaped_fitness[i])
        return population_dicts[best]
    
    # =============================
    # GA MAIN LOOP
    # =============================
    
    for gen in range(args.generations):
        print(f"\n{'='*60}")
        print(f"GENERATION {gen}")
        print(f"{'='*60}")
        
        # Sample prompts for this generation
        sample_indices = random.sample(range(len(dataset)), min(args.num_samples_per_gen, len(dataset)))
        prompts = []
        answers = []
        for idx in sample_indices:
            sample = dataset[idx]
            text = tokenizer.apply_chat_template(
                sample["prompt"],
                add_generation_prompt=True,
                tokenize=False,
            )
            prompts.append(text)
            answers.append(sample["answer"])
        
        # Distribute individuals across workers (only send ind_id, prompts, answers - no LoRA weights!)
        eval_start = time.time()
        pending = set()
        
        for ind_id in range(pop_size):
            worker_id = ind_id % args.num_gpus
            task_queues[worker_id].put((ind_id, prompts, answers))  # No lora_state - use shared memory
            pending.add(ind_id)
        
        # Collect results
        fitnesses = np.zeros(pop_size, dtype=np.float32)
        while pending:
            msg_type, ind_id, fitness = result_queue.get()
            if msg_type == "result":
                fitnesses[ind_id] = fitness
                pending.remove(ind_id)
                print(f"  Individual {ind_id}: fitness={fitness:.4f}")
        
        eval_time = time.time() - eval_start
        print(f"[GEN {gen}] {eval_time:.1f}s | Best: {np.max(fitnesses):.4f} | Mean: {np.mean(fitnesses):.4f}")
        
        # Fitness shaping: convert to centered ranks
        shaped_fitness = compute_centered_ranks(fitnesses)
        
        # Update best (using raw fitness, not shaped)
        best_idx = np.argmax(fitnesses)
        if fitnesses[best_idx] > best_fitness:
            best_fitness = fitnesses[best_idx]
            best_lora = get_from_shared(best_idx)
            stagnation_count = 0  # Reset stagnation
        else:
            stagnation_count += 1
        
        # Adaptive sigma: increase if stagnating, decrease if improving
        if stagnation_count >= 5:
            # No improvement for 5 generations - increase exploration
            current_sigma = min(current_sigma * args.sigma_adapt_rate, args.sigma_max)
            print(f"  [ADAPTIVE] Stagnation detected, increasing sigma to {current_sigma:.6f}")
            stagnation_count = 0  # Reset after adapting
        elif fitnesses[best_idx] > prev_best_fitness + 0.1:  # Significant improvement
            # Good progress - can reduce exploration slightly
            current_sigma = max(current_sigma / args.sigma_adapt_rate, args.sigma_min)
            print(f"  [ADAPTIVE] Good progress, decreasing sigma to {current_sigma:.6f}")
        
        prev_best_fitness = fitnesses[best_idx]
        
        # Get all individuals as dicts for selection
        all_population = [get_from_shared(i) for i in range(pop_size)]
        
        # Selection - get elite individuals (still keep some elitism)
        elite_indices = np.argsort(fitnesses)[-elite_n:][::-1]
        elites = [all_population[i] for i in elite_indices]
        
        # Create new population directly in shared memory
        # First: copy elites to first elite_n slots (elitism)
        for slot, elite_dict in enumerate(elites):
            copy_to_shared(slot, elite_dict)
        
        # Rest: tournament selection + crossover + mutation
        for slot in range(len(elites), pop_size):
            # Tournament selection for both parents
            p1 = tournament_select(all_population, shaped_fitness, k=args.tournament_size)
            p2 = tournament_select(all_population, shaped_fitness, k=args.tournament_size)
            
            # Crossover then mutate directly into shared memory
            crossover_to_shared(slot, p1, p2)
            # Apply mutation in-place with adaptive sigma (flattened tensor)
            flat_tensor = shared_population[slot]
            noise = torch.randn_like(flat_tensor) * current_sigma
            flat_tensor.add_(noise)
        
        # Log
        wandb.log({
            "generation": gen,
            "best_fitness": float(np.max(fitnesses)),
            "mean_fitness": float(np.mean(fitnesses)),
            "min_fitness": float(np.min(fitnesses)),
            "fitness_std": float(np.std(fitnesses)),
            "global_best_fitness": best_fitness,
            "current_sigma": current_sigma,
            "stagnation_count": stagnation_count,
            "eval_time_seconds": eval_time,
            "individuals_per_second": pop_size / eval_time,
        })
        
        print(f"[GEN {gen}] Global best so far: {best_fitness:.4f} | sigma: {current_sigma:.6f}")
        print(f"{'='*60}\n")
        sys.stdout.flush()
    
    # Shutdown workers
    print("\nShutting down workers...")
    for q in task_queues:
        q.put(None)
    for p in workers:
        p.join()
    
    # Save best LoRA
    print(f"\nSaving best LoRA to {output_dir}")
    torch.save(best_lora, os.path.join(output_dir, "best_lora.pt"))
    
    # =============================
    # POST-GA EVALUATION (run in subprocess to avoid vLLM conflicts)
    # =============================
    print("\n" + "=" * 60)
    print(f"EVALUATION AFTER GA — {args.task.upper()}")
    print("=" * 60)
    
    # Run evaluation in a subprocess to get a clean Python environment
    # (vLLM custom ops cannot be re-registered in the same process)
    import subprocess
    import json
    
    eval_script = os.path.join(os.path.dirname(__file__), "ga_post_eval.py")
    eval_cmd = [
        sys.executable, eval_script,
        "--task", args.task,
        "--seed", str(args.seed),
        "--lora_size", str(args.lora_size),
        "--samples_per_eval", str(args.samples_per_eval),
        "--output_dir", output_dir,
        "--lora_path", os.path.join(output_dir, "best_lora.pt"),
    ]
    
    print(f"Running post-GA evaluation subprocess...")
    result = subprocess.run(eval_cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    
    if result.returncode != 0:
        print(f"WARNING: Post-GA evaluation subprocess failed with code {result.returncode}")
        post_ga_results = {"accuracy": 0.0, "format_rate": 0.0, "correct": 0, "format_correct": 0, "total": 0}
    else:
        # Load results from file
        results_path = os.path.join(output_dir, "post_ga_results.json")
        if os.path.exists(results_path):
            with open(results_path, "r") as f:
                post_ga_results = json.load(f)
        else:
            print("WARNING: Could not find post_ga_results.json")
            post_ga_results = {"accuracy": 0.0, "format_rate": 0.0, "correct": 0, "format_correct": 0, "total": 0}
    
    # =============================
    # COMPARISON BARPLOT
    # =============================
    print("\n" + "=" * 60)
    print("CREATING COMPARISON BARPLOT")
    print("=" * 60)
    
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ["Accuracy", "Format Rate"]
    
        
    
    pre_ga_results = evaluate_with_lora(
        sft_model, sft_tokenizer, dataset,
        name="pre_ga",
        max_samples=args.samples_per_eval,
    )
    
    
    pre_values = [
        pre_ga_results["accuracy"] * 100,
        pre_ga_results["format_rate"] * 100,
    ]
    
    post_values = [
        post_ga_results["accuracy"] * 100,
        post_ga_results["format_rate"] * 100,
    ]
    
    x = range(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(
        [i - width / 2 for i in x],
        pre_values,
        width,
        label="After SFT (Before GA)",
        alpha=0.8,
    )
    
    bars2 = ax.bar(
        [i + width / 2 for i in x],
        post_values,
        width,
        label="After GA",
        alpha=0.8,
    )
    
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title(
        f"Model Performance: SFT vs GA\n(Qwen3-4B on {args.task.upper()})",
        fontsize=14,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics, fontsize=12)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 100)
    
    # Add value labels
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
            )
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, f"sft_vs_ga_evaluation_{args.task}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Barplot saved to: {plot_path}")
    
    # Note: LoRA is saved by the subprocess evaluation script
    lora_path = f"{output_dir}/best_lora_ga_{args.task}"
    print(f"Best LoRA saved to: {lora_path}")
    
    wandb.finish()
    print("\n" + "=" * 60)
    print("SFT + GA TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
