"""Tools for the AI agent system."""

import sys
import math
import re
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from abc import ABC, abstractmethod

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared.endee_client import EndeeClient
from shared.embeddings import EmbeddingService


@dataclass
class ToolResult:
    """Result from a tool execution."""
    success: bool
    output: str
    data: Any = None
    error: Optional[str] = None
    
    def __str__(self) -> str:
        if self.success:
            return self.output
        return f"Error: {self.error}"


@dataclass
class ToolParameter:
    """Definition of a tool parameter."""
    name: str
    type: str  # "string", "number", "boolean", "array"
    description: str
    required: bool = True
    default: Any = None
    enum: list = field(default_factory=list)


class Tool(ABC):
    """Base class for all tools."""
    
    name: str
    description: str
    parameters: list[ToolParameter]
    
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with given parameters."""
        pass
    
    def get_schema(self) -> dict:
        """Get JSON schema for the tool (OpenAI function format)."""
        properties = {}
        required = []
        
        for param in self.parameters:
            prop = {
                "type": param.type,
                "description": param.description
            }
            if param.enum:
                prop["enum"] = param.enum
            properties[param.name] = prop
            
            if param.required:
                required.append(param.name)
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }


class KnowledgeBaseTool(Tool):
    """Search the knowledge base using semantic search."""
    
    name = "search_knowledge_base"
    description = (
        "Search the AI/ML knowledge base for information about artificial intelligence, "
        "machine learning, deep learning, neural networks, LLMs, and related topics. "
        "Use this tool when you need factual information about AI concepts."
    )
    parameters = [
        ToolParameter(
            name="query",
            type="string",
            description="The search query to find relevant information"
        ),
        ToolParameter(
            name="num_results",
            type="number",
            description="Number of results to return (1-10)",
            required=False,
            default=3
        )
    ]
    
    def __init__(
        self,
        index_name: str = "agent_knowledge_base",
        endee_host: str = "http://localhost:8080"
    ):
        self.index_name = index_name
        self.client = EndeeClient(endee_host)
        self.embedder = EmbeddingService()
        self._chunks: dict[int, dict] = {}  # id -> chunk data
    
    def load_knowledge(self, chunks: list[dict]):
        """Load knowledge chunks for retrieval."""
        self._chunks = {i: chunk for i, chunk in enumerate(chunks)}
    
    def execute(self, query: str, num_results: int = 3) -> ToolResult:
        """Search the knowledge base."""
        try:
            num_results = min(max(1, int(num_results)), 10)
            
            # Embed query
            query_embedding = self.embedder.embed(query)
            
            # Search Endee
            results = self.client.search(
                index_name=self.index_name,
                query_vector=query_embedding,
                k=num_results
            )
            
            if not results:
                return ToolResult(
                    success=True,
                    output="No relevant information found in the knowledge base.",
                    data=[]
                )
            
            # Format results
            formatted = []
            for result in results:
                chunk_id = result.get("id", result.get("label", 0))
                score = result.get("distance", result.get("score", 0))
                
                if chunk_id in self._chunks:
                    chunk = self._chunks[chunk_id]
                    formatted.append({
                        "content": chunk.get("content", ""),
                        "source": chunk.get("source", "Unknown"),
                        "relevance": round(1 - score, 3) if score < 1 else round(score, 3)
                    })
            
            if not formatted:
                return ToolResult(
                    success=True,
                    output="No relevant information found.",
                    data=[]
                )
            
            # Build output text
            output_parts = [f"Found {len(formatted)} relevant results:\n"]
            for i, item in enumerate(formatted, 1):
                output_parts.append(f"\n[{i}] Source: {item['source']}")
                output_parts.append(f"Relevance: {item['relevance']}")
                output_parts.append(f"Content: {item['content'][:500]}...")
            
            return ToolResult(
                success=True,
                output="\n".join(output_parts),
                data=formatted
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Knowledge base search failed: {str(e)}"
            )


class CalculatorTool(Tool):
    """Perform mathematical calculations."""
    
    name = "calculator"
    description = (
        "Perform mathematical calculations. Supports basic arithmetic (+, -, *, /, ^), "
        "scientific functions (sin, cos, tan, sqrt, log, exp), and constants (pi, e). "
        "Use this for any numerical computations."
    )
    parameters = [
        ToolParameter(
            name="expression",
            type="string",
            description="Mathematical expression to evaluate (e.g., '2 + 2', 'sqrt(16)', '3.14 * 2^2')"
        )
    ]
    
    # Safe functions for evaluation
    SAFE_FUNCTIONS = {
        'abs': abs,
        'round': round,
        'min': min,
        'max': max,
        'sum': sum,
        'pow': pow,
        'sqrt': math.sqrt,
        'sin': math.sin,
        'cos': math.cos,
        'tan': math.tan,
        'asin': math.asin,
        'acos': math.acos,
        'atan': math.atan,
        'sinh': math.sinh,
        'cosh': math.cosh,
        'tanh': math.tanh,
        'log': math.log,
        'log10': math.log10,
        'log2': math.log2,
        'exp': math.exp,
        'floor': math.floor,
        'ceil': math.ceil,
        'factorial': math.factorial,
        'gcd': math.gcd,
        'pi': math.pi,
        'e': math.e,
        'tau': math.tau,
        'inf': float('inf'),
    }
    
    def execute(self, expression: str) -> ToolResult:
        """Evaluate a mathematical expression."""
        try:
            # Clean up expression
            expr = expression.strip()
            
            # Replace common notations
            expr = expr.replace('^', '**')  # Power notation
            expr = expr.replace('×', '*')
            expr = expr.replace('÷', '/')
            
            # Validate expression (only allow safe characters)
            if not re.match(r'^[\d\s\+\-\*\/\.\(\)\,\w]+$', expr):
                return ToolResult(
                    success=False,
                    output="",
                    error="Invalid characters in expression"
                )
            
            # Evaluate safely
            result = eval(expr, {"__builtins__": {}}, self.SAFE_FUNCTIONS)
            
            # Format result
            if isinstance(result, float):
                if result.is_integer():
                    result = int(result)
                else:
                    result = round(result, 10)
            
            return ToolResult(
                success=True,
                output=f"{expression} = {result}",
                data=result
            )
            
        except ZeroDivisionError:
            return ToolResult(
                success=False,
                output="",
                error="Division by zero"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Calculation error: {str(e)}"
            )


class DateTimeTool(Tool):
    """Get current date/time and perform date calculations."""
    
    name = "datetime"
    description = (
        "Get current date/time or perform date calculations. "
        "Can return current time, calculate date differences, or add/subtract days."
    )
    parameters = [
        ToolParameter(
            name="operation",
            type="string",
            description="Operation to perform",
            enum=["now", "date", "time", "add_days", "diff_days", "format"]
        ),
        ToolParameter(
            name="value",
            type="string",
            description="Value for the operation (date string or number of days)",
            required=False,
            default=""
        ),
        ToolParameter(
            name="format",
            type="string",
            description="Date format (e.g., '%Y-%m-%d', '%B %d, %Y')",
            required=False,
            default="%Y-%m-%d"
        )
    ]
    
    def execute(
        self,
        operation: str,
        value: str = "",
        format: str = "%Y-%m-%d"
    ) -> ToolResult:
        """Execute datetime operation."""
        try:
            now = datetime.now()
            
            if operation == "now":
                return ToolResult(
                    success=True,
                    output=f"Current date and time: {now.strftime('%Y-%m-%d %H:%M:%S')}",
                    data=now.isoformat()
                )
            
            elif operation == "date":
                return ToolResult(
                    success=True,
                    output=f"Current date: {now.strftime('%Y-%m-%d')}",
                    data=now.strftime('%Y-%m-%d')
                )
            
            elif operation == "time":
                return ToolResult(
                    success=True,
                    output=f"Current time: {now.strftime('%H:%M:%S')}",
                    data=now.strftime('%H:%M:%S')
                )
            
            elif operation == "add_days":
                days = int(value) if value else 0
                new_date = now + timedelta(days=days)
                return ToolResult(
                    success=True,
                    output=f"Date after {days} days: {new_date.strftime(format)}",
                    data=new_date.strftime(format)
                )
            
            elif operation == "diff_days":
                if not value:
                    return ToolResult(
                        success=False,
                        output="",
                        error="Please provide a date to compare"
                    )
                target = datetime.strptime(value, format)
                diff = (target - now).days
                return ToolResult(
                    success=True,
                    output=f"Days between now and {value}: {diff}",
                    data=diff
                )
            
            elif operation == "format":
                return ToolResult(
                    success=True,
                    output=f"Formatted date: {now.strftime(format)}",
                    data=now.strftime(format)
                )
            
            else:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Unknown operation: {operation}"
                )
                
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"DateTime error: {str(e)}"
            )


class TextProcessingTool(Tool):
    """
    Perform text processing operations.
    """
    
    name = "text_process"
    description = (
        "Process and analyze text. Can count words, extract keywords, "
        "summarize length, check language patterns, etc."
    )
    parameters = [
        ToolParameter(
            name="operation",
            type="string",
            description="Operation to perform",
            enum=["word_count", "char_count", "sentence_count", "extract_numbers", 
                  "extract_emails", "to_uppercase", "to_lowercase", "reverse"]
        ),
        ToolParameter(
            name="text",
            type="string",
            description="Text to process"
        )
    ]
    
    def execute(self, operation: str, text: str) -> ToolResult:
        """Execute text processing operation."""
        try:
            if operation == "word_count":
                words = len(text.split())
                return ToolResult(
                    success=True,
                    output=f"Word count: {words}",
                    data=words
                )
            
            elif operation == "char_count":
                chars = len(text)
                chars_no_space = len(text.replace(" ", ""))
                return ToolResult(
                    success=True,
                    output=f"Character count: {chars} (without spaces: {chars_no_space})",
                    data={"total": chars, "no_spaces": chars_no_space}
                )
            
            elif operation == "sentence_count":
                sentences = len(re.split(r'[.!?]+', text.strip()))
                return ToolResult(
                    success=True,
                    output=f"Sentence count: {sentences}",
                    data=sentences
                )
            
            elif operation == "extract_numbers":
                numbers = re.findall(r'-?\d+\.?\d*', text)
                return ToolResult(
                    success=True,
                    output=f"Numbers found: {', '.join(numbers) if numbers else 'None'}",
                    data=[float(n) if '.' in n else int(n) for n in numbers]
                )
            
            elif operation == "extract_emails":
                emails = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', text)
                return ToolResult(
                    success=True,
                    output=f"Emails found: {', '.join(emails) if emails else 'None'}",
                    data=emails
                )
            
            elif operation == "to_uppercase":
                result = text.upper()
                return ToolResult(
                    success=True,
                    output=result,
                    data=result
                )
            
            elif operation == "to_lowercase":
                result = text.lower()
                return ToolResult(
                    success=True,
                    output=result,
                    data=result
                )
            
            elif operation == "reverse":
                result = text[::-1]
                return ToolResult(
                    success=True,
                    output=result,
                    data=result
                )
            
            else:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Unknown operation: {operation}"
                )
                
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Text processing error: {str(e)}"
            )


class WebSearchTool(Tool):
    """Simulated web search tool."""
    
    name = "web_search"
    description = (
        "Search the web for current information. Use this for questions about "
        "recent events, current data, or information not in the knowledge base."
    )
    parameters = [
        ToolParameter(
            name="query",
            type="string",
            description="Search query"
        ),
        ToolParameter(
            name="num_results",
            type="number",
            description="Number of results to return",
            required=False,
            default=3
        )
    ]
    
    # Simulated search results for demo
    DEMO_RESULTS = {
        "endee": [
            {
                "title": "Endee - High Performance Vector Database",
                "url": "https://github.com/EndeeLabs/endee",
                "snippet": "Endee is a high-performance vector database built in C++ with HNSW indexing..."
            }
        ],
        "vector database": [
            {
                "title": "What is a Vector Database?",
                "url": "https://example.com/vector-db",
                "snippet": "Vector databases are specialized systems for storing and querying high-dimensional vectors..."
            }
        ],
        "groq": [
            {
                "title": "Groq - Fast AI Inference",
                "url": "https://groq.com",
                "snippet": "Groq provides fast AI inference using LPU technology..."
            }
        ]
    }
    
    def execute(self, query: str, num_results: int = 3) -> ToolResult:
        """Perform web search (simulated)."""
        try:
            # Find matching demo results
            results = []
            query_lower = query.lower()
            
            for keyword, keyword_results in self.DEMO_RESULTS.items():
                if keyword in query_lower:
                    results.extend(keyword_results)
            
            if not results:
                # Generic response
                results = [{
                    "title": f"Search results for: {query}",
                    "url": "https://example.com/search",
                    "snippet": f"This is a simulated search result for '{query}'. In production, this would return real web results."
                }]
            
            results = results[:num_results]
            
            # Format output
            output_parts = [f"Web search results for '{query}':\n"]
            for i, result in enumerate(results, 1):
                output_parts.append(f"\n[{i}] {result['title']}")
                output_parts.append(f"    URL: {result['url']}")
                output_parts.append(f"    {result['snippet']}")
            
            return ToolResult(
                success=True,
                output="\n".join(output_parts),
                data=results
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=f"Web search failed: {str(e)}"
            )


class FinalAnswerTool(Tool):
    """
    Tool to provide final answer to the user.
    This signals that the agent has completed its reasoning.
    """
    
    name = "final_answer"
    description = (
        "Provide the final answer to the user's question. Use this tool when you have "
        "gathered enough information and are ready to give a complete response."
    )
    parameters = [
        ToolParameter(
            name="answer",
            type="string",
            description="The final answer to provide to the user"
        )
    ]
    
    def execute(self, answer: str) -> ToolResult:
        """Return the final answer."""
        return ToolResult(
            success=True,
            output=answer,
            data={"final": True, "answer": answer}
        )


# Export all tools
ALL_TOOLS = [
    KnowledgeBaseTool,
    CalculatorTool,
    DateTimeTool,
    TextProcessingTool,
    WebSearchTool,
    FinalAnswerTool
]
