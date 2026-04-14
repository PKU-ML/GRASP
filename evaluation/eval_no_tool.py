from transformers import AutoTokenizer
import json
import os
import argparse
import vllm
import argparse
from datasets import load_dataset


TEXT_PROMPT = """
Solve the above problem efficiently and clearly. The last line of your response should be of the following format: 
'Therefore, the final answer is: <answer>{{ANSWER}}</answer>.' (without quotes), where ANSWER is the final chosen category. 
Think step by step before answering.
"""

BOX_PROMPT = """
Solve the above problem efficiently and clearly.
The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$.' (without quotes), where ANSWER is just the final number or expression that solves the problem.
Think step by step before answering.
""".strip()


def load_llm(args):
    tokenizer_path = args.model
    
    LLM = vllm.LLM(model=args.model,
                tensor_parallel_size=args.num_gpu,
                seed=42, 
                gpu_memory_utilization=0.95,
                max_num_seqs=32,
                tokenizer=tokenizer_path)
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    try:
        max_model_len = LLM.llm_engine.model_config.max_model_len
    except AttributeError:
        max_model_len = 32768
        print(f"Warning: Could not get max_model_len from model, using {max_model_len}")
    print(f"Model max length: {max_model_len} tokens")
    
    max_tokens = 16000
    sampling_params = vllm.SamplingParams(temperature=args.temperature, 
                                        max_tokens=max_tokens, 
                                        top_p=0.95,
                                        top_k=30)
    return LLM, tokenizer, sampling_params, max_model_len



def truncate_prompt(prompt: str, tokenizer, max_model_len: int, max_tokens: int = 4096) -> str:
    """
    截断prompt，确保不会超出模型的最大长度限制
    从右侧截断（保留前面的内容），在最后一个非末尾换行符处截断
    
    Args:
        prompt: 原始prompt
        tokenizer: tokenizer对象
        max_model_len: 模型的最大长度
        max_tokens: 为生成预留的token数
    
    Returns:
        截断后的prompt
    """
    # 先转换为chat template格式来准确计算token数
    try:
        formatted_prompt = tokenizer.apply_chat_template(
            [{
                'role': 'user',
                'content': prompt,
            }],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_tokens = len(tokenizer.encode(formatted_prompt, add_special_tokens=False))
    except Exception:
        # 如果失败，直接计算原始prompt的token数
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        formatted_prompt = None
    
    # 计算可用的token空间（预留生成空间）
    reserved_tokens = max_tokens + 100  # 为生成和格式预留空间
    max_prompt_tokens = max_model_len - reserved_tokens
    
    # 如果prompt本身就不长，直接返回
    if prompt_tokens <= max_prompt_tokens:
        return prompt
    
    # 需要截断：从右侧截断（保留前面的内容）
    print(f"⚠️ Prompt too long ({prompt_tokens} tokens), truncating to {max_prompt_tokens} tokens (right truncation)")
    
    # 使用二分查找找到合适的截断点（从右侧开始）
    left, right = 0, len(prompt)
    best_pos = len(prompt)
    
    while left < right:
        mid = (left + right + 1) // 2  # 向上取整，从右侧开始
        test_prompt = prompt[:mid]
        
        # 计算截断后prompt的token数
        try:
            test_formatted = tokenizer.apply_chat_template(
                [{
                    'role': 'user',
                    'content': test_prompt,
                }],
                tokenize=False,
                add_generation_prompt=True,
            )
            test_tokens = len(tokenizer.encode(test_formatted, add_special_tokens=False))
        except Exception:
            test_tokens = len(tokenizer.encode(test_prompt, add_special_tokens=False))
        
        if test_tokens <= max_prompt_tokens:
            best_pos = mid
            left = mid
        else:
            right = mid - 1
    
    # 找到最后一个非末尾换行符的位置
    truncated = prompt[:best_pos]
    
    # 从截断点向前查找最后一个非末尾的换行符
    # 排除末尾的换行符（即不是truncated的最后一个字符）
    last_newline = truncated.rstrip('\n').rfind('\n')
    
    if last_newline >= 0:
        # 找到了一个非末尾的换行符，尝试在这个位置截断
        test_truncated = prompt[:last_newline + 1]
        
        # 验证在这个位置截断不会超出限制
        try:
            test_formatted = tokenizer.apply_chat_template(
                [{
                    'role': 'user',
                    'content': test_truncated,
                }],
                tokenize=False,
                add_generation_prompt=True,
            )
            test_tokens = len(tokenizer.encode(test_formatted, add_special_tokens=False))
        except Exception:
            test_tokens = len(tokenizer.encode(test_truncated, add_special_tokens=False))
        
        if test_tokens <= max_prompt_tokens:
            truncated = test_truncated
    
    # 添加截断提示
    truncated += f"\n\n[提示：后面的内容已截断，原始长度: {len(prompt)} 字符, {prompt_tokens} tokens]"
    
    return truncated


def generate_response(prompts, LLM, tokenizer, sampling_params, max_model_len):
    truncated_prompts = []
    for i, prompt in enumerate(prompts):
        truncated = truncate_prompt(prompt, tokenizer, max_model_len, sampling_params.max_tokens)
        truncated_prompts.append(truncated)
        if truncated != prompt:
            print(f"  Sample {i}: prompt truncated")
    
    test_cases = [
        tokenizer.apply_chat_template(
            [{
                'role':'user',
                'content': prompt,
            }], 
            tokenize=False,
            add_generation_prompt=True,
        ) for prompt in truncated_prompts
    ]
    outputs = LLM.generate(test_cases, sampling_params)
    return outputs, truncated_prompts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating acc")
    parser.add_argument('--dataset', type=str, default="GRASP")
    parser.add_argument('--model', type=str, default='models/Qwen3-4B-Thinking-2507')
    parser.add_argument('--num_gpu', type=int, default=8)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--seed', type=float, default=42)
    args = parser.parse_args()
    print(args)

    dataset_name = args.dataset
    dataset = load_dataset(f"datasets/{dataset_name}")
    dataset = dataset["test"]
    print("Dataset size:", len(dataset))
    
    LLM, tokenizer, sampling_params, max_model_len = load_llm(args)

    prompts = []
    for data in dataset:
        prompt = data["prompt"] + TEXT_PROMPT # if "G1" not in args.model else BOX_PROMPT
        prompts.append(prompt)

    outputs, truncated_prompts = generate_response(prompts, LLM, tokenizer, sampling_params, max_model_len)

    results = []
    for index, output in enumerate(outputs):
        response = output.outputs[0].text
        data = dataset[index]
        if data["dataset_name"] == "erdos":
            sample_result = {
                "index": index,
                "dataset_name": data["dataset_name"],
                "task": data["task"],
                "prompt": truncated_prompts[index],
                "result": response,
                "answer": data["answer"],
                "task": data["task"],
                "nodes": data["nodes"],
                "edges": data["edges"],
                "directions": data["direction"],
                "answer_types": data["answer_type"],
                "samples": data["samples"]
            }
        elif data["dataset_name"] == "real_erdos":
            sample_result = {
                "index": index,
                "dataset_name": data["dataset_name"],
                "task": data["task"],
                "prompt": truncated_prompts[index],
                "result": response,
                "answer": data["answer"],
                "task": data["task"],
                "nodes": data["nodes"],
                "edges": data["edges"],
                "directions": data["direction"],
                "answer_types": data["answer_type"],
                "samples": data["samples"],
                "name_to_id_mapping": data["name_to_id_mapping"]
            }
            
        else:
            sample_result = {
                "index": index,
                "task": data["task"],
                "dataset_name": data["dataset_name"],
                "prompt": truncated_prompts[index],
                "result": response,
                "answer": data["answer"]
            }
        results.append(sample_result)
        print(f"✅ Sample {index + 1} completed successfully\n")
        
    save_path = f"eval_results/GRASP_no_tool"
    os.makedirs(save_path, exist_ok=True)
    model_name = args.model.split("/")[-1]
    save_path = os.path.join(save_path, f"{model_name}.json")
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results are saved to {save_path}")