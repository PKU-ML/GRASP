import logging
import os
from typing import Any, Optional
from uuid import uuid4

from verl.utils.rollout_trace import rollout_trace_op

from .base_tool import BaseTool
from .code_execution_tool import CodeExecutionTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))



class CodeExecutionToolWithReward(BaseTool):
    """带奖励机制的代码执行工具包装类。

    该工具包装了 CodeExecutionTool，并添加了奖励机制来鼓励模型使用工具：
    - 工具调用格式正确：+0.05
    - 工具执行成功：+0.1
    - 根据执行结果质量：额外 +0.05 到 +0.15

    - `get_openai_tool_schema`: 返回工具的 OpenAI 格式 schema
    - `create`: 为轨迹创建工具实例
    - `execute`: 执行工具并计算奖励
    - `calc_reward`: 计算工具的最终奖励
    - `release`: 释放工具实例
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        """
        初始化带奖励机制的代码执行工具。

        Args:
            config: 配置字典，包含以下可选配置项：
                - format_correct_reward: 格式正确的奖励 (默认: 0.05)
                - execution_success_reward: 执行成功的奖励 (默认: 0.1)
                - error_penalty: 执行错误的惩罚 (默认: -0.02)
                其他配置项会传递给底层的 CodeExecutionTool
            tool_schema: OpenAI 函数工具 schema 定义
        """
        super().__init__(config, tool_schema)
        
        # 提取奖励相关配置
        self.format_correct_reward = config.get("format_correct_reward", 0.05)
        self.execution_success_reward = config.get("execution_success_reward", 0.1)
        self.error_penalty = config.get("error_penalty", -0.02)
        
        # 创建底层工具实例（传递非奖励相关的配置）
        base_config = {k: v for k, v in config.items() 
                      if k not in ["format_correct_reward", "execution_success_reward", "error_penalty"]}
        self.base_tool = CodeExecutionTool(base_config, tool_schema)
        
        # 实例字典用于跟踪奖励状态
        self._instance_dict = {}
        
        logger.info(f"Initialized CodeExecutionToolWithReward with reward config: "
                   f"format_correct={self.format_correct_reward}, "
                   f"execution_success={self.execution_success_reward}, "
                   f"error_penalty={self.error_penalty}")

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        """返回工具的 OpenAI 格式 schema"""
        return self.base_tool.get_openai_tool_schema()

    async def create(
        self, instance_id: Optional[str] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        """创建工具实例。

        Args:
            instance_id: 工具实例 ID，如果为 None 则自动生成
            **kwargs: 传递给底层工具的额外参数

        Returns:
            instance_id: 工具实例 ID
            tool_creation_response: 工具创建响应
        """
        # 创建底层工具实例
        instance_id, response = await self.base_tool.create(instance_id=instance_id, **kwargs)
        
        # 初始化奖励跟踪状态
        self._instance_dict[instance_id] = {
            "total_reward": 0.0,
            "call_count": 0,
            "success_count": 0,
            "execution_history": [],
        }
        
        return instance_id, response

    @rollout_trace_op
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        """执行工具并计算奖励。

        Args:
            instance_id: 工具实例 ID
            parameters: 执行参数
            **kwargs: 传递给底层工具的额外参数

        Returns:
            tool_response: 工具响应
            tool_reward_score: 本次执行的即时奖励分数
            tool_metrics: 工具指标
        """
        instance_data = self._instance_dict[instance_id]
        instance_data["call_count"] += 1
        
        # 1. 检查参数格式是否正确
        code = parameters.get("code_string") or parameters.get("code", "")
        format_correct = self._check_format_correct(parameters)
        
        # 初始化奖励
        reward = 0.0
        
        # 2. 格式正确奖励
        if format_correct:
            reward += self.format_correct_reward
            logger.debug(f"Format correct reward: +{self.format_correct_reward}")
        
        # 3. 调用底层工具执行
        tool_response, base_reward, base_metrics = await self.base_tool.execute(
            instance_id, parameters, **kwargs
        )
        
        # 4. 检查执行是否成功
        execution_success = self._is_execution_successful(tool_response.text)
        
        if execution_success:
            # 执行成功奖励
            reward += self.execution_success_reward
            instance_data["success_count"] += 1
            logger.debug(f"Execution success reward: +{self.execution_success_reward}")
        else:
            # 执行失败惩罚
            reward += self.error_penalty
            logger.debug(f"Execution error penalty: {self.error_penalty}")
        
        # 更新累计奖励和历史
        instance_data["total_reward"] += reward
        instance_data["execution_history"].append({
            "parameters": parameters,
            "success": execution_success,
            "reward": reward,
        })
        
        # 构建指标
        metrics = {
            "call_count": instance_data["call_count"],
            "success_count": instance_data["success_count"],
            "success_rate": instance_data["success_count"] / instance_data["call_count"] 
                          if instance_data["call_count"] > 0 else 0.0,
            "immediate_reward": reward,
            "total_reward": instance_data["total_reward"],
            "format_correct": format_correct,
            "execution_success": execution_success,
        }
        metrics.update(base_metrics)
        
        return tool_response, reward, metrics

    def _check_format_correct(self, parameters: dict[str, Any]) -> bool:
        """检查工具调用格式是否正确。

        Args:
            parameters: 工具参数

        Returns:
            如果格式正确返回 True，否则返回 False
        """
        # 检查必需的参数是否存在
        code = parameters.get("code_string") or parameters.get("code", "")
        
        if not isinstance(code, str):
            return False
        
        if not code.strip():
            return False
        
        return True

    def _is_execution_successful(self, response_text: str) -> bool:
        """判断代码执行是否成功。

        Args:
            response_text: 工具响应文本

        Returns:
            如果执行成功返回 True，否则返回 False
        """
        if not response_text:
            return False
        
        # 检查是否包含错误信息
        if response_text.startswith("Error:"):
            return False
        
        # 检查是否包含成功执行的标志
        if "Code executed successfully" in response_text:
            return True
        
        # 如果没有错误信息，认为执行成功
        if "Error" not in response_text:
            return True
        
        return False

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        """计算工具的最终奖励。

        基于工具调用次数和成功率计算最终奖励：
        - 如果调用次数为0，返回0
        - 最终奖励 = 累计即时奖励 × 成功率系数

        Args:
            instance_id: 工具实例 ID

        Returns:
            工具的最终奖励分数
        """
        if instance_id not in self._instance_dict:
            return 0.0
        
        instance_data = self._instance_dict[instance_id]
        
        if instance_data["call_count"] == 0:
            return 0.0
        
        # 计算成功率系数
        success_rate = instance_data["success_count"] / instance_data["call_count"]
        
        # 最终奖励 = 累计即时奖励 × 成功率系数
        final_reward = instance_data["total_reward"] * success_rate
        
        logger.info(
            f"CodeExecutionTool instance {instance_id}: "
            f"call_count={instance_data['call_count']}, "
            f"success_count={instance_data['success_count']}, "
            f"success_rate={success_rate:.2f}, "
            f"total_immediate_reward={instance_data['total_reward']:.4f}, "
            f"final_reward={final_reward:.4f}"
        )
        
        return final_reward

    async def release(self, instance_id: str, **kwargs) -> None:
        """释放工具实例。

        Args:
            instance_id: 工具实例 ID
        """
        # 释放底层工具实例
        await self.base_tool.release(instance_id, **kwargs)
        
        # 清理奖励跟踪状态
        if instance_id in self._instance_dict:
            instance_data = self._instance_dict[instance_id]
            logger.debug(
                f"Releasing CodeExecutionTool instance {instance_id}: "
                f"call_count={instance_data['call_count']}, "
                f"success_count={instance_data['success_count']}, "
                f"total_reward={instance_data['total_reward']:.4f}"
            )
            del self._instance_dict[instance_id]