from vllm import LLM, SamplingParams


class VLLMWrapper:
    def __init__(self, model_path: str, max_tokens: int, **kwargs):
        if LLM is None:
            raise ImportError("vLLM is not installed. Please install it via 'pip install vllm'.")
        
        print(f"Loading vLLM model from: {model_path}...")
        self.max_tokens = max_tokens
        self.llm = LLM(model=model_path, **kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        # 获取模型的最大长度
        try:
            self.max_model_len = self.llm.llm_engine.model_config.max_model_len
        except AttributeError:
            # 如果无法直接获取，尝试从kwargs或使用默认值
            self.max_model_len = kwargs.get('max_model_len', 32768)
            print(f"Warning: Could not get max_model_len from model, using {self.max_model_len}")
        print(f"Model max length: {self.max_model_len} tokens")
        
    def generate(self, messages: list[dict], stop_tokens: list[str] = None) -> str:
        # Ensure prompt never exceeds model max length.
        messages = self.trim_messages(messages, reserved_tokens=(self.max_tokens + 256))

        # Construct prompt using chat template if available
        # Note: vLLM usually handles this, but explicit apply_chat_template ensures
        # we get the exact string format the model expects.
        prompt = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )

        sampling_params = SamplingParams(
            temperature=0.1, # Low temp for tool usage stability
            top_p=0.95,
            max_tokens=self.max_tokens,
        )

        outputs = self.llm.generate([prompt], sampling_params, use_tqdm=False)
        generated_text = outputs[0].outputs[0].text.strip()
        return generated_text

    def generate_with_metrics(self, messages: list[dict], stop_tokens: list[str] = None) -> tuple[str, dict]:
        """
        Same as generate(), but returns per-request token counts from vLLM when available.
        """
        messages = self.trim_messages(messages, reserved_tokens=(self.max_tokens + 256))

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        sampling_params = SamplingParams(
            temperature=0.1,
            top_p=0.95,
            max_tokens=self.max_tokens,
        )

        outputs = self.llm.generate([prompt], sampling_params, use_tqdm=False)
        req = outputs[0]
        gen = req.outputs[0]
        generated_text = gen.text.strip()

        prompt_tokens = None
        if getattr(req, "prompt_token_ids", None) is not None:
            prompt_tokens = len(req.prompt_token_ids)
        else:
            prompt_tokens = self.count_tokens(prompt)

        completion_tokens = None
        if getattr(gen, "token_ids", None) is not None:
            completion_tokens = len(gen.token_ids)
        else:
            completion_tokens = self.count_tokens(generated_text)

        metrics = {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
        }
        return generated_text, metrics
    
    def _manual_chat_format(self, messages: list[dict]) -> str:
        """Simple fallback formatter if tokenizer template fails."""
        prompt = ""
        for msg in messages:
            role = msg['role'].upper()
            content = msg['content']
            prompt += f"{role}: {content}\n"
        prompt += "ASSISTANT:"
        return prompt
    
    def count_tokens(self, text: str) -> int:
        """计算文本的token数量"""
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    
    def estimate_messages_tokens(self, messages: list[dict]) -> int:
        """估算messages转换为prompt后的token数量"""
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            return self.count_tokens(prompt)
        except Exception:
            # 如果apply_chat_template失败，使用简单估算
            total = 0
            for msg in messages:
                content = str(msg.get('content', ''))
                total += self.count_tokens(content)
            # 添加格式开销的估算（通常为10-20%）
            return int(total * 1.15)

    def trim_messages(
        self,
        messages: list[dict],
        reserved_tokens: int = 2048,
        keep_last_messages: int = 40,
    ) -> list[dict]:
        """
        裁剪对话历史，保证 apply_chat_template 后的 prompt token 数
        不会超过 max_model_len - reserved_tokens。

        策略：
        - 永远保留第一条 system（如果存在）
        - 优先保留最近 keep_last_messages 条消息
        - 若仍超长，继续从最老的非 system 消息开始丢弃
        """
        if not messages:
            return messages

        budget = max(0, int(self.max_model_len) - int(reserved_tokens))

        # 先做一个上限裁剪：system + 最近 N 条
        system_msg = messages[0] if messages and messages[0].get("role") == "system" else None
        tail = messages[1:] if system_msg else messages
        tail = tail[-keep_last_messages:] if keep_last_messages and len(tail) > keep_last_messages else tail
        trimmed = ([system_msg] if system_msg else []) + tail

        # 若仍超预算，迭代丢弃最老的非 system 消息直到满足
        while len(trimmed) > (1 if system_msg else 0):
            est = self.estimate_messages_tokens(trimmed)
            if est <= budget:
                break
            # drop the oldest non-system message
            drop_idx = 1 if system_msg else 0
            trimmed.pop(drop_idx)

        return trimmed
    
    def truncate_tool_result(self, tool_result: str, messages: list[dict], max_tokens_for_result: int = None) -> str:
        """
        截断tool结果，确保不会超出模型的最大长度限制
        
        Args:
            tool_result: tool返回的原始结果
            messages: 当前的messages列表（不包含新的tool结果）
            max_tokens_for_result: 为tool结果保留的最大token数（None则自动计算）
        
        Returns:
            截断后的tool结果
        """
        # 计算当前messages的token数
        current_tokens = self.estimate_messages_tokens(messages)
        
        # 计算可用的token空间, 保留一些空间给生成（max_tokens=2048）和格式开销
        reserved_tokens = self.max_tokens + 256  # 为生成和格式预留空间
        available_tokens = self.max_model_len - current_tokens - reserved_tokens
        
        # 如果max_tokens_for_result未指定，使用可用空间
        if max_tokens_for_result is None:
            # 空间不足时必须“强制小截断”，否则会把 prompt 继续撑爆
            if available_tokens <= 0:
                max_tokens_for_result = 64
            else:
                # 给 tool 结果一个合理上限，避免单次 tool 返回独占上下文
                max_tokens_for_result = min(int(available_tokens), 4096)
        
        # 如果结果本身就不长，直接返回
        result_tokens = self.count_tokens(tool_result)
        if result_tokens <= max_tokens_for_result:
            return tool_result
        
        # 需要截断：保留开头部分
        print(f"⚠️ Tool result too long ({result_tokens} tokens), truncating to {max_tokens_for_result} tokens")
        
        # 使用二分查找找到合适的截断点（按字符）
        left, right = 0, len(tool_result)
        best_pos = 0
        
        while left < right:
            mid = (left + right) // 2
            test_text = tool_result[:mid]
            tokens = self.count_tokens(test_text)
            
            if tokens <= max_tokens_for_result:
                best_pos = mid
                left = mid + 1
            else:
                right = mid
        
        truncated = tool_result[:best_pos]
        
        # 尝试在行边界处截断（如果可能）
        if best_pos < len(tool_result):
            # 向前查找最近的换行符
            last_newline = truncated.rfind('\n')
            if last_newline > best_pos * 0.8:  # 如果换行符不太远，使用它
                truncated = tool_result[:last_newline]
        
        # 添加截断提示
        truncated += f"\n\n[结果已截断，原始长度: {len(tool_result)} 字符, {result_tokens} tokens]"
        
        return truncated
