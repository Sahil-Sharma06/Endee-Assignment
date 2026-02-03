"""LLM integration for agentic AI workflows."""

import os
import json
import re
from typing import Optional, Generator, Callable
from dataclasses import dataclass, field

from groq import Groq


@dataclass
class Message:
    """A chat message."""
    role: str  # "system", "user", "assistant", "tool"
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    
    def to_dict(self) -> dict:
        msg = {"role": self.role, "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        if self.name:
            msg["name"] = self.name
        return msg


@dataclass
class LLMResponse:
    """Response from the LLM."""
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str = "stop"
    model: str = ""
    tokens_used: dict = field(default_factory=dict)
    
    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


class AgentLLM:
    """
    LLM client optimized for agentic workflows.
    
    Features:
    - Tool/function calling support
    - ReAct-style prompting
    - Conversation history management
    - Streaming responses
    """
    
    # Available models
    MODELS = {
        "llama3-8b-8192": {"context": 8192, "description": "Fast, good for most tasks"},
        "llama3-70b-8192": {"context": 8192, "description": "More capable, slower"},
        "mixtral-8x7b-32768": {"context": 32768, "description": "Large context window"},
        "gemma-7b-it": {"context": 8192, "description": "Google's Gemma model"},
    }
    
    def __init__(
        self,
        model: str = "llama-3.1-8b-instant",
        temperature: float = 0.1,
        max_tokens: int = 1024
    ):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable not set. "
                "Get your free API key at https://console.groq.com"
            )
        
        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.conversation_history: list[Message] = []
    
    def chat(
        self,
        message: str,
        system_prompt: Optional[str] = None,
        tools: Optional[list[dict]] = None,
        use_history: bool = True
    ) -> LLMResponse:
        """
        Send a chat message and get a response.
        
        Args:
            message: User message
            system_prompt: Optional system prompt
            tools: Optional list of tool schemas
            use_history: Whether to include conversation history
            
        Returns:
            LLMResponse with content and optional tool calls
        """
        messages = []
        
        # Add system prompt
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        # Add conversation history
        if use_history:
            for msg in self.conversation_history:
                messages.append(msg.to_dict())
        
        # Add current message
        messages.append({"role": "user", "content": message})
        
        # Build request
        request_params = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        
        # Note: Groq's tool calling support varies by model
        # For now, we use prompt-based tool calling
        
        # Make request
        response = self.client.chat.completions.create(**request_params)
        
        # Parse response
        choice = response.choices[0]
        content = choice.message.content or ""
        
        # Update history
        self.conversation_history.append(Message(role="user", content=message))
        self.conversation_history.append(Message(role="assistant", content=content))
        
        return LLMResponse(
            content=content,
            finish_reason=choice.finish_reason,
            model=response.model,
            tokens_used={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        )
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """Simple generation without history."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        return response.choices[0].message.content or ""
    
    def stream(
        self,
        message: str,
        system_prompt: Optional[str] = None
    ) -> Generator[str, None, None]:
        """Stream a response token by token."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": message})
        
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def parse_tool_call(self, text: str) -> Optional[dict]:
        """
        Parse a tool call from LLM output.
        
        Looks for patterns like:
        Action: tool_name
        Action Input: {"param": "value"}
        """
        action_match = re.search(r'Action:\s*(\w+)', text)
        input_match = re.search(r'Action Input:\s*(\{.+?\})', text, re.DOTALL)
        
        if action_match:
            tool_name = action_match.group(1)
            arguments = {}
            
            if input_match:
                try:
                    arguments = json.loads(input_match.group(1))
                except json.JSONDecodeError:
                    # Try with single quotes replaced
                    try:
                        fixed = input_match.group(1).replace("'", '"')
                        arguments = json.loads(fixed)
                    except:
                        pass
            
            return {
                "tool": tool_name,
                "arguments": arguments
            }
        
        return None
    
    def parse_final_answer(self, text: str) -> Optional[str]:
        """Extract final answer from LLM output."""
        match = re.search(r'Final Answer:\s*(.+?)$', text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []
    
    def add_tool_result(self, tool_name: str, result: str) -> None:
        """Add a tool result to the conversation history."""
        self.conversation_history.append(Message(
            role="tool",
            content=result,
            name=tool_name
        ))


# Prompt templates for agentic workflows
AGENT_SYSTEM_PROMPT = """You are an intelligent AI assistant with access to tools. Your goal is to help users by:

1. Understanding their question or request
2. Using available tools to gather information
3. Reasoning through the problem step by step
4. Providing a clear, accurate answer

Always think before acting. Use tools when you need external information.
Be concise but thorough in your responses."""

TOOL_USE_PROMPT = """You have access to the following tools:

{tool_descriptions}

To use a tool, respond with:
Action: <tool_name>
Action Input: {{"param1": "value1"}}

When you have enough information, respond with:
Final Answer: <your complete answer>

Remember:
- Only use one tool at a time
- Always provide Action Input as valid JSON
- Think step by step before acting"""

REASONING_PROMPT = """Let's approach this step by step:

1. First, I'll understand what's being asked
2. Then, I'll determine what information I need
3. I'll use appropriate tools to gather information
4. Finally, I'll synthesize an answer

Question: {question}

Let me think through this..."""
