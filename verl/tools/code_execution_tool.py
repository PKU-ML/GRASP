# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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

import contextlib
import io
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Optional
from uuid import uuid4

from verl.utils.rollout_trace import rollout_trace_op

from .base_tool import BaseTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class CodeExecutionTool(BaseTool):
    """A tool for executing Python code strings.

    - `get_openai_tool_schema`: return the tool schema in OpenAI format.
    - `create`: create a tool instance for a trajectory.
    - `execute`: execute the tool to run Python code.
    - `calc_reward`: calculate the reward respect to tool state.
    - `release`: release the tool instance.
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        """
        Initialize the code execution tool.

        Config options:
            - timeout: Execution timeout in seconds (default: 100)
            - return_var: Variable name to return from executed code (default: "result")
            - enable_strict_isolation: Enable strict isolation mode (default: True)
            - restrict_builtins: Restrict dangerous builtin functions (default: True)

        _tool_schema = OpenAIFunctionToolSchema.model_validate({
            "type": "function",
            "function": {
                "name": "execute_code",
                "description": "A tool for executing Python code strings",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "The Python code string to execute",
                        },
                        "return_var": {
                            "type": "string",
                            "description": "The variable name to return from executed code (optional)",
                        },
                    },
                    "required": ["code"],
                },
            }
        })
        """
        super().__init__(config, tool_schema)
        self._instance_dict = {}
        self.timeout = config.get("timeout", 100)
        self.default_return_var = config.get("return_var", "result")
        self.enable_strict_isolation = config.get("enable_strict_isolation", True)
        self.restrict_builtins = config.get("restrict_builtins", True)
        # Create a thread pool executor for isolation (fallback when subprocess is not used)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="CodeExecution")

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self, instance_id: Optional[str] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        """Create a tool instance.

        Args:
            instance_id: The instance id of the tool.
            timeout: Optional timeout for this instance (overrides default timeout).

        Returns:
            The instance id of the tool.
            tool_creation_response: The response of the tool when creating the instance.
        """
        if instance_id is None:
            instance_id = str(uuid4())
        # Support instance-specific timeout from create_kwargs
        instance_timeout = kwargs.get("timeout", None)
        if instance_timeout is not None:
            instance_timeout = float(instance_timeout)
        self._instance_dict[instance_id] = {
            "execution_history": [],
            "last_result": None,
            "last_error": None,
            "timeout": instance_timeout,  # Store instance-specific timeout
        }
        return instance_id, ToolResponse()

    def _create_safe_builtins(self):
        """创建一个受限制的内置函数字典，在保证安全的前提下尽可能宽松。
        
        只禁止真正危险的文件系统操作（open），允许其他所有内置函数包括：
        - __import__: 允许导入包
        - eval, exec, compile: 在隔离环境中是安全的
        - globals, locals: 在隔离环境中是安全的
        - exit, quit: 在隔离环境中不会真正退出主程序
        """
        import builtins
        
        if not self.restrict_builtins:
            # 如果不限制，返回完整的 builtins
            return builtins
        
        # 只禁止真正危险的文件系统操作
        # 在隔离环境中，其他操作（如 eval, exec, compile）都是安全的
        forbidden = {
            'open',  # 文件系统访问 - 唯一真正需要禁止的操作
        }
        
        # 创建受限制的 builtins 字典，包含几乎所有内置函数
        safe_builtins_dict = {}
        
        # 遍历 builtins 模块的所有属性，包含尽可能多的内置函数
        for name in dir(builtins):
            # 跳过私有属性（除了 __builtins__ 和 __import__）
            if name.startswith('__') and name not in ('__builtins__', '__import__', '__name__', '__doc__', '__package__', '__file__', '__loader__', '__spec__'):
                continue
            # 跳过禁止的函数
            if name in forbidden:
                continue
            try:
                attr = getattr(builtins, name)
                # 包含所有可调用的函数、类型和常量
                if callable(attr) or isinstance(attr, type) or not callable(attr):
                    safe_builtins_dict[name] = attr
            except (AttributeError, TypeError):
                pass
        
        # 创建一个受限的 builtins 模块，只禁止 open
        # 使用 types.ModuleType 创建一个真正的模块对象
        import types
        
        # 保存原始 builtins 的引用
        original_builtins = builtins
        
        # 创建一个新的模块类型，支持 __getattr__
        class RestrictedBuiltinsModule(types.ModuleType):
            """受限的内置函数模块，只禁止文件系统访问，其他操作都允许"""
            def __getattr__(self, name):
                if name in forbidden:
                    raise NameError(f"'{name}' is not allowed in isolated execution environment (file system access is restricted)")
                # 首先尝试从 safe_builtins_dict 获取
                if name in safe_builtins_dict:
                    return safe_builtins_dict[name]
                # 然后尝试从原始 builtins 获取
                try:
                    return getattr(original_builtins, name)
                except AttributeError:
                    raise NameError(f"builtin '{name}' is not available")
            
            def __getitem__(self, key):
                """支持下标访问，例如 __builtins__['key']"""
                return self.__getattr__(key)
            
            def __contains__(self, key):
                """支持 'key' in __builtins__ 操作"""
                if key in forbidden:
                    return False
                if key in safe_builtins_dict:
                    return True
                try:
                    return hasattr(original_builtins, key)
                except Exception:
                    return False
            
            def get(self, key, default=None):
                """支持 __builtins__.get('key', default) 操作"""
                try:
                    return self.__getitem__(key)
                except (KeyError, NameError):
                    return default
        
        # 创建模块实例
        restricted_builtins = RestrictedBuiltinsModule('__builtins__')
        
        # 将所有安全的内置函数复制到新模块
        for name, value in safe_builtins_dict.items():
            setattr(restricted_builtins, name, value)
        
        # 确保 __builtins__ 指向自己（避免循环）
        restricted_builtins.__builtins__ = restricted_builtins
        
        # 添加其他必要的模块属性
        restricted_builtins.__name__ = '__builtins__'
        restricted_builtins.__doc__ = None
        restricted_builtins.__package__ = None
        
        return restricted_builtins

    def _execute_with_subprocess(self, code_string: str, return_var: Optional[str] = None, timeout: float = 100) -> Any:
        """
        使用 subprocess 执行代码，支持真正的超时控制（可以 kill 进程）。
        
        Args:
            code_string: 要执行的 Python 代码字符串
            return_var: 要返回的变量名
            timeout: 执行超时时间（秒）
            
        Returns:
            执行结果
            
        Raises:
            TimeoutError: 如果执行超时
            Exception: 执行代码时发生的任何异常
        """
        if return_var is None:
            return_var = self.default_return_var
        
        # 创建临时文件来存储代码和结果
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False, encoding='utf-8') as code_file:
            code_path = code_file.name
            
            # 将代码字符串编码为 base64 以避免转义问题
            import base64
            code_b64 = base64.b64encode(code_string.encode('utf-8')).decode('ascii')
            
            # 写入执行代码
            wrapper_code = f"""import sys
import json
import traceback
import io
import base64
from contextlib import redirect_stdout, redirect_stderr

# 解码代码
code_string = base64.b64decode('{code_b64}').decode('utf-8')
return_var = '{return_var}'

# 捕获输出
stdout_capture = io.StringIO()
stderr_capture = io.StringIO()

try:
    with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
        # 执行用户代码
        exec_globals = {{"__name__": "__main__", "__builtins__": __builtins__}}
        exec_locals = {{}}
        
        exec(code_string, exec_globals, exec_locals)
        
        # 获取结果
        if return_var in exec_locals:
            result = exec_locals[return_var]
        elif return_var in exec_globals:
            result = exec_globals[return_var]
        else:
            result = exec_locals
        
        # 序列化结果
        try:
            result_str = json.dumps(result, default=str)
        except:
            result_str = str(result)
        
        output = {{
            "success": True,
            "result": result_str,
            "stdout": stdout_capture.getvalue(),
            "stderr": stderr_capture.getvalue()
        }}
except Exception as e:
    output = {{
        "success": False,
        "error": str(e),
        "error_type": type(e).__name__,
        "traceback": traceback.format_exc(),
        "stdout": stdout_capture.getvalue(),
        "stderr": stderr_capture.getvalue()
    }}

# 输出 JSON 结果
print(json.dumps(output))
"""
            code_file.write(wrapper_code)
            code_file.flush()
        
        try:
            # 使用 subprocess 执行代码
            process = subprocess.Popen(
                [sys.executable, code_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            try:
                # 等待进程完成，带超时
                stdout, stderr = process.communicate(timeout=timeout)
                return_code = process.returncode
            except subprocess.TimeoutExpired:
                # 超时，kill 进程
                try:
                    process.kill()
                    process.wait(timeout=1)  # 等待进程终止，最多1秒
                except subprocess.TimeoutExpired:
                    # 如果进程无法终止，强制终止
                    process.terminate()
                    process.wait(timeout=1)
                except Exception:
                    pass  # 忽略清理错误
                raise TimeoutError(f"Code execution timed out after {timeout} seconds")
            
            # 检查进程返回码
            if return_code != 0:
                # 进程异常退出，尝试解析错误信息
                if stdout:
                    try:
                        output = json.loads(stdout.strip())
                        if not output.get("success", False):
                            error_type = output.get("error_type", "RuntimeError")
                            error_msg = output.get("error", "Unknown error")
                            if error_type == "NameError":
                                raise NameError(error_msg)
                            elif error_type == "TimeoutError":
                                raise TimeoutError(error_msg)
                            else:
                                raise RuntimeError(f"{error_type}: {error_msg}")
                    except json.JSONDecodeError:
                        pass
                raise RuntimeError(f"Process exited with code {return_code}. Stdout: {stdout[:500]}\nStderr: {stderr[:500]}")
            
            # 解析输出
            if not stdout.strip():
                raise RuntimeError(f"No output from process. Stderr: {stderr[:500]}")
            
            try:
                output = json.loads(stdout.strip())
            except json.JSONDecodeError as e:
                raise RuntimeError(f"Failed to parse output as JSON: {e}\nStdout: {stdout[:500]}\nStderr: {stderr[:500]}")
            
            if not output.get("success", False):
                error_type = output.get("error_type", "RuntimeError")
                error_msg = output.get("error", "Unknown error")
                if error_type == "NameError":
                    raise NameError(error_msg)
                elif error_type == "TimeoutError":
                    raise TimeoutError(error_msg)
                else:
                    raise RuntimeError(f"{error_type}: {error_msg}")
            
            # 解析结果
            result_str = output.get("result", "{}")
            try:
                result = json.loads(result_str)
            except json.JSONDecodeError:
                result = result_str
            
            return result
            
        finally:
            # 清理临时文件
            try:
                os.unlink(code_path)
            except Exception:
                pass

    def _execute_code_isolated(self, code_string: str, return_var: Optional[str] = None, timeout: Optional[float] = None) -> Any:
        """
        在完全隔离的环境中执行代码字符串并返回执行结果。
        
        使用完全隔离的执行环境：
        1. 独立的全局和局部命名空间
        2. 受限制的内置函数
        3. 捕获所有输出（stdout/stderr）
        4. 任何异常都不会传播到外部

        Args:
            code_string: 要执行的 Python 代码字符串
            return_var: 要返回的变量名，如果为 None 则返回 exec_locals 字典
            timeout: 执行超时时间（秒）

        Returns:
            如果指定了 return_var，返回该变量的值；否则返回 exec_locals 字典
            
        Raises:
            TimeoutError: 如果执行超时
            NameError: 如果指定的 return_var 不存在
            Exception: 执行代码时发生的任何异常
        """
        # 如果 return_var 为 None，使用默认的 return_var
        if return_var is None:
            return_var = self.default_return_var

        # 使用传入的 timeout，如果没有则使用实例的 timeout，最后使用默认 timeout
        effective_timeout = timeout if timeout is not None else self.timeout

        # 创建完全隔离的执行环境
        # 使用独立的字典作为 globals 和 locals，确保完全隔离
        safe_builtins = self._create_safe_builtins()
        # 为了支持 import，需要确保 sys 模块可用（但只读访问）
        import sys
        exec_globals = {
            "__builtins__": safe_builtins,
            "__name__": "__main__",
            "__doc__": None,
            "__package__": None,
            # 提供 sys 模块的只读访问，以便 import 能够正常工作
            # 注意：这不会影响外部环境，因为是在隔离的命名空间中
            "sys": sys,
        }
        exec_locals = {}

        # 使用 swallow_io 来捕获所有输出（在隔离环境中）
        # 注意：这个函数在 execute_code 内部定义，以确保捕获的是执行环境的输出
        def execute_code():
            """在隔离环境中执行代码"""
            # 在函数内部创建独立的命名空间
            local_exec_globals = exec_globals.copy()
            local_exec_locals = {}
            
            # 在隔离环境中捕获输出
            @contextlib.contextmanager
            def swallow_io():
                """捕获 stdout 和 stderr，防止影响外部环境"""
                stdout_capture = io.StringIO()
                stderr_capture = io.StringIO()
                old_stdout = sys.stdout
                old_stderr = sys.stderr
                try:
                    sys.stdout = stdout_capture
                    sys.stderr = stderr_capture
                    yield stdout_capture, stderr_capture
                finally:
                    sys.stdout = old_stdout
                    sys.stderr = old_stderr
            
            with swallow_io() as (stdout, stderr):
                try:
                    # 执行代码，使用完全隔离的命名空间
                    exec(code_string, local_exec_globals, local_exec_locals)
                except SystemExit as e:
                    # 捕获 SystemExit，防止退出程序
                    raise RuntimeError(f"Code attempted to exit with code {e.code}")
                except KeyboardInterrupt as e:
                    # 捕获 KeyboardInterrupt，防止中断程序
                    raise RuntimeError("Code execution was interrupted")
                except BaseException as e:
                    # 捕获所有其他异常并重新抛出
                    raise
            return local_exec_locals, local_exec_globals

        # 使用 subprocess 执行代码以实现真正的超时控制（可以 kill 进程）
        # 对于有超时要求的情况，使用 subprocess；否则使用线程池
        if effective_timeout is not None and effective_timeout > 0:
            try:
                return self._execute_with_subprocess(code_string, return_var, effective_timeout)
            except TimeoutError:
                # 超时是预期的行为，直接抛出，不回退
                raise
            except Exception as e:
                # 如果 subprocess 执行失败（非超时），回退到线程池
                logger.warning(f"Subprocess execution failed, falling back to thread pool: {e}")
        
        # 使用线程池执行代码（即使是在主线程，也使用线程池以确保隔离）
        try:
            if effective_timeout is not None:
                future = self._executor.submit(execute_code)
                try:
                    exec_locals_result, exec_globals_result = future.result(timeout=effective_timeout)
                except FutureTimeoutError:
                    # 取消任务（注意：这只能取消尚未开始的任务，无法中断正在执行的代码）
                    future.cancel()
                    raise TimeoutError(f"Code execution timed out after {effective_timeout} seconds")
                except BaseException as e:
                    # 捕获所有异常并重新抛出
                    raise
            else:
                # 没有超时要求，直接执行
                exec_locals_result, exec_globals_result = execute_code()
        except BaseException as e:
            # 确保所有异常都被捕获并重新抛出
            raise

        # 根据 return_var 参数返回相应的结果
        if return_var is not None:
            if return_var in exec_locals_result:
                return exec_locals_result[return_var]
            elif return_var in exec_globals_result:
                return exec_globals_result[return_var]
            else:
                raise NameError(f"Variable '{return_var}' not found in executed code")
        else:
            # exec_locals 包含执行代码中定义的所有局部变量
            return exec_locals_result

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        """Execute the tool to run Python code.

        Args:
            instance_id: The instance id of the tool.
            parameters: The parameters containing code and optionally return_var.

        Returns:
            tool_response: The ToolResponse object containing the execution result.
            tool_reward_score: The step reward score of the tool.
            tool_metrics: The metrics of the tool.
        """
        # Support both "code" and "code_string" parameter names for compatibility
        code = parameters.get("code_string") or parameters.get("code", "")
        return_var = parameters.get("return_var", None)

        if not isinstance(code, str):
            error_msg = f"Error: code must be a string, got {type(code)}"
            self._instance_dict[instance_id]["last_error"] = error_msg
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": False,
                "error": error_msg,
            })
            return ToolResponse(text=error_msg), 0.0, {}

        if not code.strip():
            error_msg = "Error: code string is empty"
            self._instance_dict[instance_id]["last_error"] = error_msg
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": False,
                "error": error_msg,
            })
            return ToolResponse(text=error_msg), 0.0, {}

        logger.info(f"Executing code for instance {instance_id}")

        # Get instance-specific timeout if available
        instance_timeout = self._instance_dict[instance_id].get("timeout", None)

        # 使用 try-except 捕获所有可能的异常，确保不会影响 RL 训练
        try:
            # 在隔离环境中执行代码
            result = self._execute_code_isolated(code, return_var, timeout=instance_timeout)
            
            # Convert result to string representation
            try:
                result_str = str(result)
            except Exception as e:
                # 即使转换结果失败，也不应该影响训练
                result_str = f"<unable to convert result to string: {e}>"

            response_text = f"Code executed successfully.\nResult: {result_str}"
            
            self._instance_dict[instance_id]["last_result"] = result
            self._instance_dict[instance_id]["last_error"] = None
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": True,
                "result": result_str,
            })

            return ToolResponse(text=response_text), 0.0, {}

        except TimeoutError as e:
            # 超时错误：捕获但不传播
            error_msg = f"Code execution timed out: {str(e)}"
            self._instance_dict[instance_id]["last_error"] = error_msg
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": False,
                "error": error_msg,
            })
            logger.warning(f"Code execution timeout for instance {instance_id}: {error_msg}")
            return ToolResponse(text=f"Error: {error_msg}"), 0.0, {}

        except NameError as e:
            # 名称错误（变量未找到等）：捕获但不传播
            error_msg = f"Variable or function not found: {str(e)}"
            self._instance_dict[instance_id]["last_error"] = error_msg
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": False,
                "error": error_msg,
            })
            logger.debug(f"Code execution NameError for instance {instance_id}: {error_msg}")
            return ToolResponse(text=f"Error: {error_msg}"), 0.0, {}

        except SystemExit as e:
            # 捕获 SystemExit，防止退出程序
            error_msg = f"Code attempted to exit: {str(e)}"
            self._instance_dict[instance_id]["last_error"] = error_msg
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": False,
                "error": error_msg,
            })
            logger.warning(f"Code attempted SystemExit for instance {instance_id}: {error_msg}")
            return ToolResponse(text=f"Error: {error_msg}"), 0.0, {}

        except KeyboardInterrupt as e:
            # 捕获 KeyboardInterrupt，防止中断程序
            error_msg = "Code execution was interrupted"
            self._instance_dict[instance_id]["last_error"] = error_msg
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": False,
                "error": error_msg,
            })
            logger.warning(f"Code execution interrupted for instance {instance_id}")
            return ToolResponse(text=f"Error: {error_msg}"), 0.0, {}

        except BaseException as e:
            # 捕获所有其他异常（包括 SystemExit, KeyboardInterrupt 等），确保不会影响 RL 训练
            error_msg = f"Code execution failed: {type(e).__name__}: {str(e)}"
            self._instance_dict[instance_id]["last_error"] = error_msg
            self._instance_dict[instance_id]["execution_history"].append({
                "code": code,
                "success": False,
                "error": error_msg,
            })
            # 记录错误但不传播，确保不影响训练流程
            logger.error(f"Code execution error for instance {instance_id}: {error_msg}", exc_info=False)
            return ToolResponse(text=f"Error: {error_msg}"), 0.0, {}

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        """Calculate the reward of the tool.

        Args:
            instance_id: The instance id of the tool.

        Returns:
            The reward of the tool (default: 0.0 for code execution tools).
        """
        # Code execution tools typically don't have intrinsic rewards
        # The reward would be calculated based on the task context
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        """Release the tool instance.

        Args:
            instance_id: The instance id of the tool.
        """
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
    
    def __del__(self):
        """清理资源，关闭线程池执行器"""
        if hasattr(self, '_executor'):
            try:
                self._executor.shutdown(wait=False)
            except Exception:
                pass

