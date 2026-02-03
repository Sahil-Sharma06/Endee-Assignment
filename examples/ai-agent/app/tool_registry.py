"""Tool registry for managing and executing agent tools."""

import json
from typing import Optional, Type
from dataclasses import dataclass, field

from .tools import Tool, ToolResult, ALL_TOOLS


@dataclass
class ToolCall:
    """Represents a tool call request."""
    tool_name: str
    arguments: dict
    call_id: str = ""
    
    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "call_id": self.call_id
        }


@dataclass
class ToolExecutionResult:
    """Result of executing a tool call."""
    call: ToolCall
    result: ToolResult
    execution_time_ms: float = 0
    
    def to_dict(self) -> dict:
        return {
            "call": self.call.to_dict(),
            "success": self.result.success,
            "output": self.result.output,
            "error": self.result.error
        }


class ToolRegistry:
    """Registry for managing and executing tools."""
    
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._usage_stats: dict[str, int] = {}
    
    def register(self, tool: Tool) -> None:
        """Register a tool instance."""
        self._tools[tool.name] = tool
        self._usage_stats[tool.name] = 0
    
    def register_class(self, tool_class: Type[Tool], **kwargs) -> Tool:
        """Register a tool class (instantiates it)."""
        tool = tool_class(**kwargs)
        self.register(tool)
        return tool
    
    def register_defaults(self, **kwargs) -> None:
        """Register all default tools."""
        for tool_class in ALL_TOOLS:
            try:
                self.register_class(tool_class, **kwargs)
            except TypeError:
                # Tool doesn't accept kwargs
                self.register_class(tool_class)
    
    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self._tools.keys())
    
    def get_tool_descriptions(self) -> str:
        """Get human-readable descriptions of all tools."""
        descriptions = []
        for name, tool in self._tools.items():
            params = ", ".join([
                f"{p.name}: {p.type}" + ("?" if not p.required else "")
                for p in tool.parameters
            ])
            descriptions.append(f"- {name}({params}): {tool.description}")
        return "\n".join(descriptions)
    
    def get_schemas(self) -> list[dict]:
        """Get OpenAI-format schemas for all tools."""
        return [tool.get_schema() for tool in self._tools.values()]
    
    def get_schemas_json(self) -> str:
        """Get schemas as JSON string."""
        return json.dumps(self.get_schemas(), indent=2)
    
    def execute(self, tool_name: str, **kwargs) -> ToolResult:
        """Execute a tool by name with given arguments."""
        tool = self._tools.get(tool_name)
        
        if not tool:
            return ToolResult(
                success=False,
                output="",
                error=f"Unknown tool: {tool_name}. Available tools: {', '.join(self.list_tools())}"
            )
        
        try:
            # Track usage
            self._usage_stats[tool_name] = self._usage_stats.get(tool_name, 0) + 1
            
            # Execute tool
            result = tool.execute(**kwargs)
            return result
            
        except TypeError as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Invalid arguments for {tool_name}: {str(e)}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Tool execution failed: {str(e)}"
            )
    
    def execute_call(self, call: ToolCall) -> ToolExecutionResult:
        """Execute a ToolCall object."""
        import time
        
        start = time.time()
        result = self.execute(call.tool_name, **call.arguments)
        elapsed = (time.time() - start) * 1000
        
        return ToolExecutionResult(
            call=call,
            result=result,
            execution_time_ms=elapsed
        )
    
    def parse_tool_call(self, text: str) -> Optional[ToolCall]:
        """
        Parse a tool call from text.
        
        Supports formats:
        - JSON: {"tool": "name", "arguments": {...}}
        - Function-like: tool_name(arg1=value1, arg2=value2)
        """
        text = text.strip()
        
        # Try JSON format
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                tool_name = data.get("tool") or data.get("name") or data.get("tool_name")
                arguments = data.get("arguments") or data.get("args") or data.get("parameters") or {}
                
                if tool_name:
                    return ToolCall(
                        tool_name=tool_name,
                        arguments=arguments
                    )
        except json.JSONDecodeError:
            pass
        
        # Try function-like format: tool_name(arg1=val1, arg2=val2)
        import re
        match = re.match(r'(\w+)\((.*)\)', text, re.DOTALL)
        if match:
            tool_name = match.group(1)
            args_str = match.group(2).strip()
            
            arguments = {}
            if args_str:
                # Parse key=value pairs
                # Handle quoted strings and nested structures
                for part in self._split_args(args_str):
                    if '=' in part:
                        key, value = part.split('=', 1)
                        key = key.strip()
                        value = value.strip()
                        
                        # Parse value
                        arguments[key] = self._parse_value(value)
            
            return ToolCall(
                tool_name=tool_name,
                arguments=arguments
            )
        
        return None
    
    def _split_args(self, args_str: str) -> list[str]:
        """Split argument string by commas, respecting quotes and brackets."""
        parts = []
        current = ""
        depth = 0
        in_quotes = False
        quote_char = None
        
        for char in args_str:
            if char in '"\'':
                if not in_quotes:
                    in_quotes = True
                    quote_char = char
                elif char == quote_char:
                    in_quotes = False
                current += char
            elif char in '([{':
                depth += 1
                current += char
            elif char in ')]}':
                depth -= 1
                current += char
            elif char == ',' and depth == 0 and not in_quotes:
                parts.append(current.strip())
                current = ""
            else:
                current += char
        
        if current.strip():
            parts.append(current.strip())
        
        return parts
    
    def _parse_value(self, value: str) -> any:
        """Parse a string value into appropriate Python type."""
        value = value.strip()
        
        # Remove quotes
        if (value.startswith('"') and value.endswith('"')) or \
           (value.startswith("'") and value.endswith("'")):
            return value[1:-1]
        
        # Try JSON
        try:
            return json.loads(value)
        except:
            pass
        
        # Try number
        try:
            if '.' in value:
                return float(value)
            return int(value)
        except:
            pass
        
        # Return as string
        return value
    
    def get_usage_stats(self) -> dict[str, int]:
        """Get tool usage statistics."""
        return dict(self._usage_stats)
    
    def reset_stats(self) -> None:
        """Reset usage statistics."""
        self._usage_stats = {name: 0 for name in self._tools}


def create_default_registry(**kwargs) -> ToolRegistry:
    """Create a registry with all default tools registered."""
    registry = ToolRegistry()
    registry.register_defaults(**kwargs)
    return registry
