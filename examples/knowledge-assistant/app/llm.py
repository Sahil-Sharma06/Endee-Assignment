"""Groq LLM integration for RAG response generation."""

import os
from typing import List, Optional, Dict, Any, Generator
from dataclasses import dataclass

try:
    from groq import Groq
except ImportError:
    Groq = None


@dataclass
class Message:
    """Represents a chat message."""
    role: str  # "system", "user", or "assistant"
    content: str


@dataclass
class LLMResponse:
    """Response from the LLM."""
    content: str
    model: str
    usage: Dict[str, int]
    finish_reason: str


# Available Groq models
AVAILABLE_MODELS = {
    "llama3-8b-8192": "Llama 3 8B - Fast and efficient",
    "llama3-70b-8192": "Llama 3 70B - More capable",
    "mixtral-8x7b-32768": "Mixtral 8x7B - Long context",
    "gemma-7b-it": "Gemma 7B - Google's model",
}

DEFAULT_MODEL = "llama-3.1-8b-instant"


class GroqLLM:
    """
    Groq LLM client for RAG response generation.
    
    Example:
        llm = GroqLLM()
        response = llm.generate("What is machine learning?")
        print(response.content)
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024
    ):
        """
        Initialize the Groq LLM client.
        
        Args:
            api_key: Groq API key (defaults to GROQ_API_KEY env var)
            model: Model to use (defaults to GROQ_MODEL env var or llama3-8b-8192)
            temperature: Sampling temperature (0-2, lower = more deterministic)
            max_tokens: Maximum tokens in response
        """
        if Groq is None:
            raise ImportError(
                "groq package not installed. Install with: pip install groq"
            )
        
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Groq API key not found. Set GROQ_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        self.client = Groq(api_key=self.api_key)
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt for context
            temperature: Override default temperature
            max_tokens: Override default max tokens
        
        Returns:
            LLMResponse with content and metadata
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        return self._chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
    
    def chat(
        self,
        messages: List[Message],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """
        Send a chat conversation to the LLM.
        
        Args:
            messages: List of Message objects
            system_prompt: Optional system prompt
            temperature: Override temperature
            max_tokens: Override max tokens
        
        Returns:
            LLMResponse
        """
        formatted = []
        
        if system_prompt:
            formatted.append({"role": "system", "content": system_prompt})
        
        for msg in messages:
            formatted.append({"role": msg.role, "content": msg.content})
        
        return self._chat(
            formatted,
            temperature=temperature,
            max_tokens=max_tokens
        )
    
    def _chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> LLMResponse:
        """Internal method to call Groq API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens
        )
        
        choice = response.choices[0]
        
        return LLMResponse(
            content=choice.message.content,
            model=response.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            },
            finish_reason=choice.finish_reason
        )
    
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> Generator[str, None, None]:
        """
        Generate a streaming response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Override temperature
            max_tokens: Override max tokens
        
        Yields:
            Text chunks as they're generated
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature or self.temperature,
            max_tokens=max_tokens or self.max_tokens,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    
    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        
        Note: This is a rough estimate. Actual tokenization varies by model.
        """
        # Rough estimate: ~4 characters per token
        return len(text) // 4
    
    @staticmethod
    def list_models() -> Dict[str, str]:
        """List available Groq models."""
        return AVAILABLE_MODELS.copy()


# RAG-specific prompts
RAG_SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions based on the provided context.

Instructions:
- Answer the question using ONLY the information from the context provided
- If the context doesn't contain enough information to answer, say so clearly
- Be concise but comprehensive
- If you quote from the context, indicate it
- Do not make up information that's not in the context"""

RAG_PROMPT_TEMPLATE = """Context:
{context}

Question: {question}

Answer based on the context above:"""

CONVERSATIONAL_RAG_SYSTEM_PROMPT = """You are a helpful AI assistant engaged in a conversation. Answer questions based on the provided context and conversation history.

Instructions:
- Use the context to answer questions accurately
- Consider the conversation history for context
- If you don't know something from the context, say so
- Be conversational but accurate
- Do not make up information"""


def create_rag_prompt(context: str, question: str) -> str:
    """Create a RAG prompt with context and question."""
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


def get_llm(
    model: Optional[str] = None,
    temperature: float = 0.7
) -> GroqLLM:
    """
    Get a configured LLM instance.
    
    Args:
        model: Optional model override
        temperature: Temperature setting
    
    Returns:
        GroqLLM instance
    """
    return GroqLLM(model=model, temperature=temperature)


if __name__ == "__main__":
    # Test the LLM
    print("Testing Groq LLM Integration...")
    print(f"\nAvailable models:")
    for model, desc in AVAILABLE_MODELS.items():
        print(f"  - {model}: {desc}")
    
    try:
        llm = GroqLLM()
        print(f"\n✅ Connected to Groq API")
        print(f"📊 Using model: {llm.model}")
        
        # Test generation
        print("\n🔄 Testing generation...")
        response = llm.generate(
            "What is the capital of France? Reply in one sentence.",
            temperature=0.3
        )
        
        print(f"📝 Response: {response.content}")
        print(f"📊 Tokens used: {response.usage}")
        
        # Test RAG prompt
        print("\n🔄 Testing RAG prompt...")
        context = "Paris is the capital and largest city of France. It has a population of over 2 million people."
        question = "What is the capital of France and how many people live there?"
        
        prompt = create_rag_prompt(context, question)
        response = llm.generate(prompt, system_prompt=RAG_SYSTEM_PROMPT)
        
        print(f"📝 RAG Response: {response.content}")
        
    except ValueError as e:
        print(f"\n⚠️  Configuration error: {e}")
        print("   Set your GROQ_API_KEY in the .env file")
    except Exception as e:
        print(f"\n❌ Error: {e}")
