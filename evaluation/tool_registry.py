import json
import inspect
from typing import Dict, Any, Callable, List
import tools  # Import the concrete tools module

class ToolRegistry:
    def __init__(self, config_path: str = "toolconfig.json"):
        self.tools: Dict[str, Callable] = {}
        self.schemas: List[Dict] = []
        self._load_config(config_path)

    def _load_config(self, path: str):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                self.schemas = json.load(f)
        except FileNotFoundError:
            raise RuntimeError(f"Tool config not found at {path}")

        # Register functions dynamically based on config
        for schema in self.schemas:
            func_name = schema['function']['name']
            if hasattr(tools, func_name):
                func = getattr(tools, func_name)
                self.tools[func_name] = func
            else:
                print(f"Warning: Tool '{func_name}' defined in config but not found in tools.py")

    def get_system_prompt_snippet(self) -> str:
        """
        Generates the system prompt section describing tools.
        PURELY based on config, no hardcoding.
        """
        description = "You have access to the following tools:\n\n"
        for schema in self.schemas:
            description += json.dumps(schema, indent=2) + "\n"
        
        # description += "\nTo use a tool, please output a JSON object using STRICTLY this format:\n"
        # description += '{"name": "tool_name", "arguments": {"arg_name": "value"}}\n'
        # description += 'For example: {"name": "query_neighbor_information", "arguments": {"node_index": 1, "data_source": "cora", "k": 1}}\n{"name": "execute_code", "arguments": {"code_string": "x=3\\ny=12\\nresult=x+y\n"}}\n'
        return description

    def call(self, tool_call: Dict[str, Any]) -> str:
        name = tool_call.get("name")
        args = tool_call.get("arguments", {})

        if name not in self.tools:
            return json.dumps({"error": f"Tool '{name}' not found."})

        func = self.tools[name]
        
        # Verify arguments against function signature
        sig = inspect.signature(func)
        try:
            # Bind arguments to check for missing/extra args
            bound_args = sig.bind(**args)
            bound_args.apply_defaults()
            
            # Execute
            result = func(*bound_args.args, **bound_args.kwargs)
            return str(result)
            
        except TypeError as e:
            return json.dumps({"error": f"Argument mismatch: {str(e)}"})
        except Exception as e:
            return json.dumps({"error": f"Internal tool execution error: {str(e)}"})