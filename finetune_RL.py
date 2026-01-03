# -*- coding: utf-8 -*-
"""
Multi-task GRPO Training Script
Supports: dapo_math, gsm8k, countdown
"""

import argparse
import os
import torch
import re
import gc
import random
import numpy as np
import pandas as pd
from datasets import load_dataset, Dataset
from vllm import SamplingParams
sys.path.appen(".")


# Parse arguments first to set CUDA device
parser = argparse.ArgumentParser(description='GRPO Training with multiple tasks')
parser.add_argument('--task', type=str, default='gsm8k', 
                    choices=['dapo_math', 'gsm8k', 'countdown'],
                    help='Task to train on: dapo_math, gsm8k, or countdown')
parser.add_argument('--gpu', type=int, default=0, help='GPU device to use')
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--max_steps', type=int, default=0, help='Maximum training steps')
parser.add_argument('--output_dir', type=str, default=None, help='Output directory (default: outputs_{task})')
parser.add_argument('--skip_sft', action='store_true', help='Skip SFT pre-training phase')
parser.add_argument('--skip_eval', action='store_true', help='Skip evaluation phases')
parser.add_argument('--sft_subset', type=int, default=0, help='Number of SFT examples to use (0 = all)')
args = parser.parse_args()

# Set GPU
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

# Set random seeds for reproducibility
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

from unsloth import FastLanguageModel

# Configuration
max_seq_length = 2048
lora_rank = 32
output_dir = args.output_dir or f"outputs_{args.task}"

print(f"\n{'='*50}")
print(f"Training Task: {args.task}")
print(f"GPU: {args.gpu}")
print(f"Output Directory: {output_dir}")
print(f"Max Steps: {args.max_steps}")
print(f"{'='*50}\n")

# Load model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-Base",
    max_seq_length=max_seq_length,
    load_in_4bit=True,
    fast_inference=True,
    max_lora_rank=lora_rank,
    gpu_memory_utilization=0.6,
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
    random_state=3407,
)

# Task-specific configurations
reasoning_start = "<start_working_out>"
reasoning_end = "<end_working_out>"
solution_start = "<SOLUTION>"
solution_end = "</SOLUTION>"

# System prompts for each task
SYSTEM_PROMPTS = {
    'dapo_math': f"""You are given a problem.
Think about the problem and provide your working out.
Place it between {reasoning_start} and {reasoning_end}.
Then, provide your solution between {solution_start}{solution_end}""",
    
    'gsm8k': f"""You are given a math word problem.
Think step by step and show your reasoning.
Place your working out between {reasoning_start} and {reasoning_end}.
Then, provide your final numerical answer between {solution_start}{solution_end}""",
    
    'countdown': f"""You are given a Countdown numbers game.
You must reach the target number using the given numbers and basic operations (+, -, *, /).
Each number can only be used once.
Show your working out between {reasoning_start} and {reasoning_end}.
Then, provide your solution expression between {solution_start}{solution_end}"""
}

system_prompt = SYSTEM_PROMPTS[args.task]

# Chat template
chat_template = \
    "{% if messages[0]['role'] == 'system' %}" \
        "{{ messages[0]['content'] + eos_token }}" \
        "{% set loop_messages = messages[1:] %}" \
    "{% else %}" \
        "{{ '" + system_prompt + "' + eos_token }}" \
        "{% set loop_messages = messages %}" \
    "{% endif %}" \
    "{% for message in loop_messages %}" \
        "{% if message['role'] == 'user' %}" \
            "{{ message['content'] }}" \
        "{% elif message['role'] == 'assistant' %}" \
            "{{ message['content'] + eos_token }}" \
        "{% endif %}" \
    "{% endfor %}" \
    "{% if add_generation_prompt %}{{ '" + reasoning_start + "' }}" \
    "{% endif %}"

tokenizer.chat_template = chat_template

# Regexes for format and number extraction (same as in other training scripts)
solution_end_regex = r"</SOLUTION>[\s]{0,}" + "(?:" + re.escape(tokenizer.eos_token) + ")?"
match_format = re.compile(
    rf"{reasoning_end}.*?{solution_start}(.+?){solution_end_regex}[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL
)
match_numbers = re.compile(
    solution_start + r".*?[\s]{0,}([-]?[\d\.\,]{1,})",
    flags=re.MULTILINE | re.DOTALL
)


# ============================================================================
# Dataset Loading Functions
# ============================================================================

def load_dapo_math():
    """Load DAPO Math dataset"""
    dataset = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train")
    dataset = dataset.map(lambda x: {
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": x["prompt"]},
        ],
        "answer": x["solution"],
    })
    return dataset


def load_gsm8k():
    """Load GSM8K dataset"""
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    
    def extract_answer(text):
        if "####" not in text:
            return text
        return text.split("####")[1].strip()
    
    dataset = dataset.map(lambda x: {
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": x["question"]},
        ],
        "answer": extract_answer(x["answer"]),
    })
    return dataset


def load_countdown():
    """Load/Generate Countdown dataset"""
    # Generate countdown puzzles programmatically
    import random
    random.seed(42)
    
    def generate_countdown_puzzle():
        """Generate a solvable countdown puzzle"""
        # Pick 6 numbers (mix of small 1-10 and large 25,50,75,100)
        small = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        large = [25, 50, 75, 100]
        
        nums = random.sample(small, 4) + random.sample(large, 2)
        random.shuffle(nums)
        
        # Generate a target by combining some numbers
        # Simple approach: use 2-3 numbers with operations
        a, b = random.sample(nums, 2)
        op = random.choice(['+', '-', '*'])
        if op == '+':
            target = a + b
        elif op == '-':
            target = abs(a - b)
        else:
            target = a * b
        
        # Add another operation sometimes
        if random.random() > 0.5 and len(nums) > 2:
            c = random.choice([n for n in nums if n not in [a, b]])
            op2 = random.choice(['+', '-'])
            if op2 == '+':
                target = target + c
            else:
                target = abs(target - c)
        
        # Ensure target is in reasonable range
        target = max(100, min(999, target))
        
        return {
            "numbers": nums,
            "target": target,
            "solution": str(target)  # The target itself is the answer to reach
        }
    
    # Generate puzzles
    puzzles = [generate_countdown_puzzle() for _ in range(10000)]
    
    def format_puzzle(puzzle):
        nums_str = ", ".join(map(str, puzzle["numbers"]))
        return {
            "prompt": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Target: {puzzle['target']}\nNumbers: {nums_str}\n\nUse the numbers to reach the target."},
            ],
            "answer": str(puzzle["target"]),
            "numbers": puzzle["numbers"],
            "target": puzzle["target"],
        }
    
    formatted = [format_puzzle(p) for p in puzzles]
    return Dataset.from_list(formatted)


DATASET_LOADERS = {
    'dapo_math': load_dapo_math,
    'gsm8k': load_gsm8k,
    'countdown': load_countdown,
}


solution_end_regex = r"</SOLUTION>[\s]{0,}" + "(?:" + re.escape(tokenizer.eos_token) + ")?"

match_format = re.compile(
    rf"{reasoning_end}.*?" \
    rf"{solution_start}(.+?){solution_end_regex}" \
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL
)

match_numbers = re.compile(
    solution_start + r".*?[\s]{0,}([-]?[\d\.\,]{1,})",
    flags=re.MULTILINE | re.DOTALL
)


def match_format_exactly(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        if match_format.search(response) is not None:
            score += 3.0
        scores.append(score)
    return scores


def match_format_approximately(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        score += 0.5 if response.count(reasoning_end) == 1 else -1.0
        score += 0.5 if response.count(solution_start) == 1 else -1.0
        score += 0.5 if response.count(solution_end) == 1 else -1.0
        scores.append(score)
    return scores


def check_answer(prompts, completions, answer, **kwargs):
    responses = [completion[0]["content"] for completion in completions]
    extracted_responses = [
        guess.group(1) if (guess := match_format.search(r)) is not None else None
        for r in responses
    ]
    
    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        score = 0
        if guess is None:
            scores.append(-2.0)
            continue
        if guess == true_answer:
            score += 5.0
        elif guess.strip() == true_answer.strip():
            score += 3.5
        else:
            try:
                ratio = float(guess) / float(true_answer)
                if 0.9 <= ratio <= 1.1:
                    score += 2.0
                elif 0.8 <= ratio <= 1.2:
                    score += 1.5
                else:
                    score -= 2.5
            except:
                score -= 4.5
        scores.append(score)
    return scores


global PRINTED_TIMES
PRINTED_TIMES = 0
PRINT_EVERY_STEPS = 5


def check_numbers(prompts, completions, answer, **kwargs):
    global PRINTED_TIMES
    question = prompts[0][-1]["content"]
    responses = [completion[0]["content"] for completion in completions]
    extracted_responses = [
        guess.group(1) if (guess := match_numbers.search(r)) is not None else None
        for r in responses
    ]
    
    scores = []
    if PRINTED_TIMES % PRINT_EVERY_STEPS == 0:
        print('*'*20 + f"Question:\n{question}", f"\nAnswer:\n{answer[0]}", 
              f"\nResponse:\n{responses[0]}", f"\nExtracted:\n{extracted_responses[0]}")
    PRINTED_TIMES += 1
    
    for guess, true_answer in zip(extracted_responses, answer):
        if guess is None:
            scores.append(-2.5)
            continue
        try:
            true_answer = float(true_answer.strip())
            guess = float(guess.strip().replace(",", ""))
            scores.append(3.5 if guess == true_answer else -1.5)
        except:
            scores.append(0)
    return scores


# Countdown-specific reward function
def check_countdown_solution(prompts, completions, answer, numbers=None, target=None, **kwargs):
    """Check if countdown solution is valid and reaches target"""
    responses = [completion[0]["content"] for completion in completions]
    extracted_responses = [
        guess.group(1) if (guess := match_format.search(r)) is not None else None
        for r in responses
    ]
    
    scores = []
    for i, (expr, true_target) in enumerate(zip(extracted_responses, answer)):
        if expr is None:
            scores.append(-2.5)
            continue
        
        try:
            # Try to evaluate the expression
            result = eval(expr.strip())
            target_val = float(true_target)
            
            if result == target_val:
                scores.append(5.0)
            elif abs(result - target_val) <= 5:
                scores.append(3.0)
            elif abs(result - target_val) <= 10:
                scores.append(1.5)
            else:
                scores.append(-1.0)
        except:
            # If expression can't be evaluated, check if it contains the target number
            try:
                if true_target in expr:
                    scores.append(0.5)
                else:
                    scores.append(-1.5)
            except:
                scores.append(-2.0)
    
    return scores



# ============================================================================
# SFT Pre-training (for format learning)
# ============================================================================



# Load task dataset
print(f"\nLoading {args.task} dataset...")
dataset = DATASET_LOADERS[args.task]()
print(f"Dataset size: {len(dataset)}")

# Filter by length
tokenized = dataset.map(
    lambda x: {"tokens": tokenizer.apply_chat_template(x["prompt"], add_generation_prompt=True, tokenize=True)},
    batched=True,
)
tokenized = tokenized.map(lambda x: {"L": len(x["tokens"])})

maximum_length = int(np.quantile(tokenized["L"], 0.9))
print(f"Max Length (90th percentile): {maximum_length}")

dataset = dataset.select(np.where(np.array(tokenized["L"]) <= maximum_length)[0])
del tokenized



"""Pre-train on formatting examples"""
print("\n" + "="*50)
print("SFT PRE-TRAINING FOR FORMAT")
print("="*50 + "\n")

# Build an SFT dataset appropriate for the selected task. The SFT training
# code expects a DataFrame with columns: `expected_answer`, `problem`,
# `generated_solution`.
if args.task == 'gsm8k':
    ds = load_dataset("openai/gsm8k", "main", split="train")
    def _map_gsm8k(x):
        ans = x.get("answer", "")
        if "####" in ans:
            expected = ans.split("####", 1)[1].strip()
        else:
            expected = ans
        gen = reasoning_start + "" + reasoning_end + solution_start + expected + solution_end
        return {"expected_answer": expected, "problem": x.get("question", ""), "generated_solution": gen}
    sft_dataset = ds.map(_map_gsm8k)
    sft_dataset = sft_dataset.to_pandas()[["expected_answer", "problem", "generated_solution"]]
elif args.task == 'dapo_math':
    ds = load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train")
    def _map_dapo(x):
        expected = x.get("solution", "")
        gen = reasoning_start + "" + reasoning_end + solution_start + expected + solution_end
        return {"expected_answer": expected, "problem": x.get("prompt", ""), "generated_solution": gen}
    sft_dataset = ds.map(_map_dapo)
    sft_dataset = sft_dataset.to_pandas()[["expected_answer", "problem", "generated_solution"]]
else:
    # Countdown or fallback: reuse the generated countdown dataset
    ds = load_countdown()
    def _map_countdown(x):
        expected = str(x.get("answer", x.get("target", "")))
        gen = reasoning_start + "" + reasoning_end + solution_start + expected + solution_end
        return {"expected_answer": expected, "problem": x.get("prompt", ""), "generated_solution": gen}
    sft_dataset = ds.map(_map_countdown)
    sft_dataset = sft_dataset.to_pandas()[["expected_answer", "problem", "generated_solution"]]

is_number = pd.to_numeric(pd.Series(sft_dataset["expected_answer"]), errors="coerce").notnull()
sft_dataset = sft_dataset.iloc[np.where(is_number)[0]]

# Optionally subsample the SFT dataset to speed up pre-training
if args.sft_subset and len(sft_dataset) > args.sft_subset:
    sft_dataset = sft_dataset.sample(n=args.sft_subset, random_state=args.seed).reset_index(drop=True)
    print(f"Subsampled SFT dataset to {len(sft_dataset)} examples (seed={args.seed})")

def format_sft(x):
    thoughts = x["generated_solution"].replace("<think>", "").replace("</think>", "").strip()
    final_prompt = reasoning_start + thoughts + reasoning_end + \
                    solution_start + x["expected_answer"] + solution_end
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": x["problem"]},
        {"role": "assistant", "content": final_prompt},
    ]

sft_dataset["Messages"] = sft_dataset.apply(format_sft, axis=1)
sft_dataset["N"] = sft_dataset["Messages"].apply(lambda x: len(tokenizer.apply_chat_template(x)))
sft_dataset = sft_dataset.loc[sft_dataset["N"] <= max_seq_length/2].copy()
sft_dataset["text"] = tokenizer.apply_chat_template(sft_dataset["Messages"].values.tolist(), tokenize=False)
sft_dataset = Dataset.from_pandas(sft_dataset)

from trl import SFTTrainer, SFTConfig
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=sft_dataset,
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=32,
        gradient_accumulation_steps=1,
        warmup_steps=5,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.001,
        lr_scheduler_type="linear",
        seed=3407,
        report_to="wandb",
        output_dir=f"{output_dir}_sft",
    ),
)
trainer.train()

del sft_dataset
torch.cuda.empty_cache()
gc.collect()

from vllm import SamplingParams
from trl import GRPOConfig, GRPOTrainer
max_prompt_length = maximum_length + 1
max_completion_length = max_seq_length - max_prompt_length


# Select reward functions based on task
if args.task == 'countdown':
    reward_funcs = [
        match_format_exactly,
        match_format_approximately,
        check_countdown_solution,
    ]
else:
    reward_funcs = [
        match_format_exactly,
        match_format_approximately,
        check_answer,
        check_numbers,
    ]


vllm_sampling_params = SamplingParams(
    min_p=0.1,
    top_p=1.0,
    top_k=-1,
    seed=3407,
    stop=[tokenizer.eos_token],
    include_stop_str_in_output=True,
)   

training_args = GRPOConfig(
    vllm_sampling_params=vllm_sampling_params,
    temperature=1.0,
    learning_rate=5e-6,
    weight_decay=0.001,
    warmup_ratio=0.1,
    lr_scheduler_type="linear",
    optim="adamw_8bit",
    logging_steps=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_generations=2,
    max_prompt_length=max_prompt_length,
    max_completion_length=max_completion_length,
    max_steps=args.max_steps,
    save_steps=250,
    report_to="wandb",
    output_dir=output_dir,
    run_name=f"grpo_{args.task}",
)

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=reward_funcs,
    args=training_args,
    train_dataset=dataset,
)

# Check for existing checkpoint
checkpoint_path = None
"""
if os.path.exists(output_dir):
    checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if checkpoints:
        latest = max(checkpoints, key=lambda x: int(x.split("-")[1]))
        checkpoint_path = os.path.join(output_dir, latest)
        print(f"\nResuming from checkpoint: {checkpoint_path}")
"""
trainer.train(resume_from_checkpoint=checkpoint_path)

# Save final LoRA
lora_save_path = f"grpo_saved_lora_{args.task}"
model.save_lora(lora_save_path)
print(f"\nLoRA saved to: {lora_save_path}")



# Evaluation
import matplotlib.pyplot as plt
    
def evaluate_with_lora(lora_path=None):
    """Evaluate model with optional LoRA"""
    eval_sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.95,
        max_tokens=2048,
        stop=[tokenizer.eos_token],
    )
    
    num_samples = min(100, len(dataset))
    # Always use 100 examples (or all if <100), matching sft.py
    rng = random.Random(args.seed)
    if len(dataset) >= num_samples:
        indices = rng.sample(range(len(dataset)), num_samples)
    else:
        indices = list(range(len(dataset)))
    
    correct = 0
    format_correct = 0
    total = 0
    
    lora_request = model.load_lora(lora_path) if lora_path else None
    
    # Prepare per-eval QA output file (pre vs post determined by lora_path)
    os.makedirs(output_dir, exist_ok=True)
    eval_qa_path = os.path.join(output_dir, "pre_eval_qa.txt" if lora_path is None else "post_eval_qa.txt")
    with open(eval_qa_path, "w", encoding="utf-8") as eval_f:
        for idx in indices:
            sample = dataset[idx]
            text = tokenizer.apply_chat_template(sample["prompt"], add_generation_prompt=True, tokenize=False)
            try:
                output = model.fast_generate(
                    [text],
                    sampling_params=eval_sampling_params,
                    lora_request=lora_request,
                )[0].outputs[0].text
            except Exception as e:
                print(f"Error: {e}")
                output = f"<ERROR: {e}>"

            # Format and correctness flags
            is_format_correct = False
            is_correct = False
            if match_format.search(output) is not None:
                is_format_correct = True
                extracted = match_numbers.search(output)
                if extracted:
                    guess = extracted.group(1).strip().replace(",", "")
                    try:
                        if float(guess) == float(sample["answer"].strip()):
                            is_correct = True
                    except:
                        pass
            if is_format_correct:
                format_correct += 1
            if is_correct:
                correct += 1

            # Determine raw question text (prefer explicit fields)
            raw_q = None
            for key in ("question", "problem", "prompt", "text", "numbers"):
                if key in sample and sample.get(key) is not None:
                    raw_q = sample.get(key)
                    break
            if isinstance(raw_q, list):
                try:
                    raw_q = tokenizer.apply_chat_template(raw_q, add_generation_prompt=True, tokenize=False)
                except Exception:
                    raw_q = str(raw_q)
            elif isinstance(raw_q, (dict, tuple)):
                raw_q = str(raw_q)

            # Extract numeric/explicit answer if present
            extracted_ans = None
            try:
                m = match_format.search(output)
            except Exception:
                m = None
            if m:
                extracted_ans = m.group(1).strip().replace(',', '')
            else:
                m2 = match_numbers.search(output)
                if m2:
                    extracted_ans = m2.group(1).strip().replace(',', '')

            # write QA record (one block per sample), now with CORRECT/FORMAT_CORRECT flags
            try:
                eval_f.write(f"=== Sample {idx} ===\n")
                eval_f.write("QUESTION:\n")
                eval_f.write((raw_q if raw_q is not None else text).replace('\r', '') + "\n\n")
                eval_f.write("MODEL OUTPUT:\n")
                eval_f.write(str(output).replace('\r', '') + "\n\n")
                eval_f.write("EXTRACTED_ANSWER:\n")
                eval_f.write(str(extracted_ans if extracted_ans is not None else "") + "\n\n")
                eval_f.write("GROUND TRUTH:\n")
                gt = sample.get("answer") or sample.get("solution") or sample.get("target") or ""
                eval_f.write(str(gt) + "\n\n")
                eval_f.write(f"CORRECT: {is_correct}\n")
                eval_f.write(f"FORMAT_CORRECT: {is_format_correct}\n\n")
                eval_f.flush()
            except Exception:
                pass

            total += 1
            if total % 10 == 0:
                print(f"Evaluated {total}/{num_samples}...")
    
    return {
        "accuracy": correct / total if total > 0 else 0,
        "format_rate": format_correct / total if total > 0 else 0,
        "correct": correct,
        "format_correct": format_correct,
        "total": total
    }

# Evaluate before GRPO (without LoRA)
print("\n" + "="*50)
print(f"EVALUATING MODEL BEFORE GRPO ON {args.task.upper()}")
print("="*50 + "\n")
pre_grpo_results = evaluate_with_lora(lora_path=None)

# Evaluate after GRPO (with LoRA)
print("\n" + "="*50)
print(f"EVALUATING MODEL AFTER GRPO ON {args.task.upper()}")
print("="*50 + "\n")
post_grpo_results = evaluate_with_lora(lora_path=lora_save_path)
print(f"\nPost-GRPO Results:")
print(f"  Accuracy: {post_grpo_results['accuracy']:.2%} ({post_grpo_results['correct']}/{post_grpo_results['total']})")
print(f"  Format Rate: {post_grpo_results['format_rate']:.2%} ({post_grpo_results['format_correct']}/{post_grpo_results['total']})")

# Create comparison barplot
print("\n" + "="*50)
print("CREATING COMPARISON BARPLOT")
print("="*50 + "\n")

fig, ax = plt.subplots(figsize=(10, 6))

metrics = ['Accuracy', 'Format Rate']
pre_values = [pre_grpo_results['accuracy'] * 100, pre_grpo_results['format_rate'] * 100]
post_values = [post_grpo_results['accuracy'] * 100, post_grpo_results['format_rate'] * 100]

x = range(len(metrics))
width = 0.35

bars1 = ax.bar([i - width/2 for i in x], pre_values, width, label='Before GRPO', color='steelblue', alpha=0.8)
bars2 = ax.bar([i + width/2 for i in x], post_values, width, label='After GRPO', color='coral', alpha=0.8)

ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_title(f'Model Performance: Before vs After GRPO Training\n(Qwen3-4B on {args.task.upper()})', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=12)
ax.legend(fontsize=11)
ax.set_ylim(0, 100)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=10)

for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3), textcoords="offset points",
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()


# Save with task-specific filename
plot_filename = args.output_dir + f'/grpo_evaluation_results_{args.task}.png'
plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
print(f"Barplot saved to: {plot_filename}")
plt.close()
    
# Print summary
print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"Task: {args.task}")


print("\n" + "="*50)
print("TRAINING COMPLETE")
print("="*50 + "\n")

