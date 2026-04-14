# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import re


def extract_answer(text):
    """Extract the answer from <answer>...</answer> tags."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def normalize_answer(s):
    """Normalize answer string for comparison."""
    if not isinstance(s, str):
        s = str(s)
    # Remove leading/trailing whitespace and convert to lowercase
    s = s.strip().lower()
    # Remove extra whitespace
    s = re.sub(r'\s+', ' ', s)
    return s


def compute_score(solution_str: str, ground_truth: str, format_score: float = 0.0) -> float:
    """Compute reward score for graph classification tasks (e.g., cora, arxiv, pubmed).
    
    Args:
        solution_str: The solution text containing the model's answer
        ground_truth: The ground truth answer (can be a string or comma-separated list)
        format_score: Score to return if format is incorrect (default: 0.0)
    
    Returns:
        float: 1.0 if answer matches ground truth, format_score otherwise
    """
    # Extract answer from <answer> tags
    pred = extract_answer(solution_str)
    
    if pred is None:
        return format_score
    
    # Normalize prediction
    pred_normalized = normalize_answer(pred)
    
    # Handle ground truth (can be string or comma-separated list)
    # if isinstance(ground_truth, str):
    # ground_truths = [gt.strip() for gt in ground_truth.split(",")]
    # elif isinstance(ground_truth, list):
    #     ground_truths = [str(gt).strip() for gt in ground_truth]
    # else:
    #     ground_truths = [str(ground_truth).strip()]
    
    # Normalize and check for exact match
    # for gt in ground_truths:
    gt_normalized = normalize_answer(ground_truth)
    if pred_normalized == gt_normalized:
        return 1.0
    
    return format_score

