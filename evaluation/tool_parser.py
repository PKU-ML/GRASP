import json
import re
from typing import Optional, Dict, List, Any, Tuple


class ToolCallParser:
    def __init__(self, tool_schemas: List[Dict]):
        self.tool_names = {t["function"]["name"] for t in tool_schemas}
    

    def parse(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Parses tool call from text.
        Supports format: {'name': '...', 'arguments': {...}}
        Handles cases where arguments may contain code strings with braces and newlines.
        """
        # Find the pattern {'name': ... or {"name": ...
        # Support both single and double quotes
        name_pattern = r"['\"]name['\"]\s*:\s*"
        arguments_pattern = r"['\"]arguments['\"]\s*:\s*"
        
        # Find 'name': position
        name_match = re.search(name_pattern, text)
        if not name_match:
            print("====")
            print("Cannot find 'name' key")
            print("text", text)
            print("====")
            return False, "Cannot find 'name' key"
        
        # Find 'arguments': position
        arguments_match = re.search(arguments_pattern, text)
        if not arguments_match:
            print("====")
            print("Cannot find 'arguments' key")
            print("text", text)
            print("====")
            return False, "Cannot find 'arguments' key"
        
        # Parse name value (string)
        name_start = name_match.end()
        name_value, name_end = self._parse_string_value(text, name_start)
        if name_value is None:
            print("Cannot parse name value")
            return False, "Cannot parse name value"
        
        # Parse arguments value (dictionary)
        arguments_start = arguments_match.end()
        arguments_value, arguments_end = self._parse_dict_value(text, arguments_start)
        if arguments_value is None:
            print("Cannot parse arguments value")
            return False, "Cannot parse arguments value"
        
        result = {
            "name": name_value,
            "arguments": arguments_value
        }
        
        if self._validate_structure(result):
            return True, result
        
        print("Validation failed")
        return False, "Validation failed"
    
    def _parse_string_value(self, text: str, start_pos: int) -> Tuple[Optional[str], int]:
        """
        Parse a string value starting at start_pos.
        Handles both single and double quotes, and escaped characters.
        Returns (parsed_value, end_position) or (None, end_position) on error.
        """
        # Skip whitespace
        i = start_pos
        while i < len(text) and text[i].isspace():
            i += 1
        
        if i >= len(text):
            return None, i
        
        # Determine quote type
        quote_char = None
        if text[i] == "'":
            quote_char = "'"
        elif text[i] == '"':
            quote_char = '"'
        else:
            return None, i
        
        i += 1  # Skip opening quote
        value_parts = []
        
        while i < len(text):
            if text[i] == '\\':
                # Handle escape sequence
                if i + 1 < len(text):
                    next_char = text[i + 1]
                    if next_char == 'n':
                        value_parts.append('\n')
                    elif next_char == 't':
                        value_parts.append('\t')
                    elif next_char == 'r':
                        value_parts.append('\r')
                    elif next_char == '\\':
                        value_parts.append('\\')
                    elif next_char == quote_char:
                        value_parts.append(quote_char)
                    else:
                        value_parts.append(next_char)
                    i += 2
                else:
                    value_parts.append('\\')
                    i += 1
            elif text[i] == quote_char:
                # End of string
                return ''.join(value_parts), i + 1
            else:
                value_parts.append(text[i])
                i += 1
        
        # Unclosed string
        return None, i
    
    def _parse_dict_value(self, text: str, start_pos: int) -> Tuple[Optional[Dict], int]:
        """
        Parse a dictionary value starting at start_pos.
        Handles nested structures and string values that may contain braces.
        Returns (parsed_dict, end_position) or (None, end_position) on error.
        """
        # Skip whitespace
        i = start_pos
        while i < len(text) and text[i].isspace():
            i += 1
        
        if i >= len(text) or text[i] != '{':
            return None, i
        
        i += 1  # Skip opening brace
        result = {}
        
        # Skip whitespace after opening brace
        while i < len(text) and text[i].isspace():
            i += 1
        
        # Handle empty dict
        if i < len(text) and text[i] == '}':
            return {}, i + 1
        
        while i < len(text):
            # Skip whitespace
            while i < len(text) and text[i].isspace():
                i += 1
            
            if i >= len(text):
                break
            
            if text[i] == '}':
                # End of dictionary
                return result, i + 1
            
            # Parse key
            key, i = self._parse_string_value(text, i)
            if key is None:
                return None, i
            
            # Skip whitespace after key
            while i < len(text) and text[i].isspace():
                i += 1
            
            # Expect colon
            if i >= len(text) or text[i] != ':':
                return None, i
            i += 1
            
            # Skip whitespace after colon
            while i < len(text) and text[i].isspace():
                i += 1
            
            # Parse value
            if i >= len(text):
                return None, i
            
            # Check if value is a string
            if text[i] == "'" or text[i] == '"':
                value, i = self._parse_string_value(text, i)
                if value is None:
                    return None, i
                result[key] = value
            # Check if value is a dictionary
            elif text[i] == '{':
                value, i = self._parse_dict_value(text, i)
                if value is None:
                    return None, i
                result[key] = value
            # Check if value is a list
            elif text[i] == '[':
                value, i = self._parse_list_value(text, i)
                if value is None:
                    return None, i
                result[key] = value
            # Check if value is a number or boolean or null
            else:
                value, i = self._parse_primitive_value(text, i)
                if value is None:
                    return None, i
                result[key] = value
            
            # Skip whitespace after value
            while i < len(text) and text[i].isspace():
                i += 1
            
            # Check for comma or closing brace
            if i >= len(text):
                break
            
            if text[i] == '}':
                return result, i + 1
            elif text[i] == ',':
                i += 1
            else:
                # Unexpected character
                return None, i
        
        return None, i
    
    def _parse_list_value(self, text: str, start_pos: int) -> Tuple[Optional[List], int]:
        """
        Parse a list value starting at start_pos.
        Returns (parsed_list, end_position) or (None, end_position) on error.
        """
        # Skip whitespace
        i = start_pos
        while i < len(text) and text[i].isspace():
            i += 1
        
        if i >= len(text) or text[i] != '[':
            return None, i
        
        i += 1  # Skip opening bracket
        result = []
        
        # Skip whitespace after opening bracket
        while i < len(text) and text[i].isspace():
            i += 1
        
        # Handle empty list
        if i < len(text) and text[i] == ']':
            return result, i + 1
        
        while i < len(text):
            # Skip whitespace
            while i < len(text) and text[i].isspace():
                i += 1
            
            if i >= len(text):
                break
            
            if text[i] == ']':
                return result, i + 1
            
            # Parse value
            if text[i] == "'" or text[i] == '"':
                value, i = self._parse_string_value(text, i)
            elif text[i] == '{':
                value, i = self._parse_dict_value(text, i)
            elif text[i] == '[':
                value, i = self._parse_list_value(text, i)
            else:
                value, i = self._parse_primitive_value(text, i)
            
            if value is None:
                return None, i
            
            result.append(value)
            
            # Skip whitespace after value
            while i < len(text) and text[i].isspace():
                i += 1
            
            if i >= len(text):
                break
            
            if text[i] == ']':
                return result, i + 1
            elif text[i] == ',':
                i += 1
            else:
                return None, i
        
        return None, i
    
    def _parse_primitive_value(self, text: str, start_pos: int) -> Tuple[Optional[Any], int]:
        """
        Parse a primitive value (number, boolean, null) starting at start_pos.
        Returns (parsed_value, end_position) or (None, end_position) on error.
        """
        # Skip whitespace
        i = start_pos
        while i < len(text) and text[i].isspace():
            i += 1
        
        if i >= len(text):
            return None, i
        
        # Try to parse as boolean or null
        if text[i:].startswith('True'):
            return True, i + 4
        elif text[i:].startswith('False'):
            return False, i + 5
        elif text[i:].startswith('None'):
            return None, i + 4
        elif text[i:].startswith('null'):
            return None, i + 4
        
        # Try to parse as number
        num_pattern = r'-?\d+\.?\d*'
        match = re.match(num_pattern, text[i:])
        if match:
            num_str = match.group(0)
            try:
                if '.' in num_str:
                    return float(num_str), i + len(num_str)
                else:
                    return int(num_str), i + len(num_str)
            except ValueError:
                pass
        
        return None, i

    def _validate_structure(self, data: Dict) -> bool:
        """Check if JSON is exactly {"name": "...", "arguments": ...}"""
        if not isinstance(data, dict):
            print("It is not a dict")
            return False

        required_keys = {"name", "arguments"}
        if not required_keys.issubset(data.keys()):
            print("Not have full parameters")
            return False

        # Optional: Validate name is in known tools (though strict parsing might not require this,
        # checking it helps avoid false positives from other JSON in text)
        if data["name"] not in self.tool_names:
            print("not a known tool")
            return False

        return True
