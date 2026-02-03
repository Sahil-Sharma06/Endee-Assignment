"""ReAct agent implementation with tool calling."""

import os
import re
import json
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Generator
from enum import Enum

from groq import Groq

from .tools import ToolResult, KnowledgeBaseTool
from .tool_registry import ToolRegistry, ToolCall, create_default_registry


class AgentState(Enum):
    """Current state of the agent."""
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    FINISHED = "finished"
    ERROR = "error"


@dataclass
class ThoughtStep:
    """A single step in the agent's reasoning process."""
    step_number: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[dict] = None
    observation: Optional[str] = None
    is_final: bool = False
    
    def to_dict(self) -> dict:
        return {
            "step": self.step_number,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "is_final": self.is_final
        }


@dataclass
class AgentResponse:
    """Final response from the agent."""
    answer: str
    steps: list[ThoughtStep]
    total_time_ms: float
    model: str
    success: bool = True
    error: Optional[str] = None
    
    @property
    def num_steps(self) -> int:
        return len(self.steps)
    
    def get_trace(self) -> str:
        """Get a human-readable trace of the agent's reasoning."""
        lines = ["=" * 60, "Agent Reasoning Trace", "=" * 60]
        
        for step in self.steps:
            lines.append(f"\n📝 Step {step.step_number}")
            lines.append(f"💭 Thought: {step.thought}")
            
            if step.action:
                lines.append(f"🔧 Action: {step.action}")
                if step.action_input:
                    lines.append(f"   Input: {json.dumps(step.action_input, indent=2)}")
            
            if step.observation:
                obs = step.observation[:500] + "..." if len(step.observation) > 500 else step.observation
                lines.append(f"👁️ Observation: {obs}")
        
        lines.append("\n" + "=" * 60)
        lines.append(f"✅ Final Answer: {self.answer}")
        lines.append(f"⏱️ Total Time: {self.total_time_ms:.1f}ms")
        lines.append(f"📊 Steps: {self.num_steps}")
        lines.append("=" * 60)
        
        return "\n".join(lines)


# ReAct prompt template
REACT_SYSTEM_PROMPT = """You are an AI assistant that uses tools to answer questions. You follow the ReAct framework:

1. THINK about what you need to do
2. ACT by using a tool
3. OBSERVE the result
4. REPEAT until you have enough information
5. Provide FINAL ANSWER

Available Tools:
{tool_descriptions}

Response Format:
Always respond in this exact format:

Thought: [Your reasoning about what to do next]
Action: [tool_name]
Action Input: {{"param1": "value1", "param2": "value2"}}

OR when you have the final answer:

Thought: [Your final reasoning]
Final Answer: [Your complete answer to the user]

Rules:
- Always start with a Thought
- Use tools to gather information before answering
- Action Input must be valid JSON
- Only use one tool per step
- When you have enough info, provide Final Answer
- Be concise but thorough
"""

REACT_USER_TEMPLATE = """Question: {question}

Previous steps:
{history}

Continue your reasoning:"""


class ReActAgent:
    """
    ReAct Agent that combines reasoning and acting.
    
    Uses an LLM to think through problems and execute tools
    to gather information before providing final answers.
    """
    
    def __init__(
        self,
        model: str = "llama-3.1-8b-instant",
        max_steps: int = 10,
        temperature: float = 0.1,
        tool_registry: Optional[ToolRegistry] = None,
        verbose: bool = False
    ):
        self.model = model
        self.max_steps = max_steps
        self.temperature = temperature
        self.verbose = verbose
        
        # Initialize LLM client
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not set")
        self.client = Groq(api_key=api_key)
        
        # Initialize tool registry
        self.registry = tool_registry or create_default_registry()
        
        # State
        self.state = AgentState.IDLE
        self.current_steps: list[ThoughtStep] = []
    
    def run(self, question: str) -> AgentResponse:
        """
        Run the agent to answer a question.
        
        Args:
            question: The user's question
            
        Returns:
            AgentResponse with the answer and reasoning trace
        """
        start_time = time.time()
        self.state = AgentState.THINKING
        self.current_steps = []
        
        try:
            for step_num in range(1, self.max_steps + 1):
                step = self._execute_step(question, step_num)
                self.current_steps.append(step)
                
                if self.verbose:
                    print(f"\n📝 Step {step_num}")
                    print(f"💭 {step.thought[:100]}...")
                    if step.action:
                        print(f"🔧 {step.action}")
                
                if step.is_final:
                    self.state = AgentState.FINISHED
                    elapsed = (time.time() - start_time) * 1000
                    
                    return AgentResponse(
                        answer=step.observation or step.thought,
                        steps=self.current_steps,
                        total_time_ms=elapsed,
                        model=self.model
                    )
            
            # Max steps reached
            self.state = AgentState.FINISHED
            elapsed = (time.time() - start_time) * 1000
            
            # Try to synthesize an answer from what we have
            final_answer = self._synthesize_answer(question)
            
            return AgentResponse(
                answer=final_answer,
                steps=self.current_steps,
                total_time_ms=elapsed,
                model=self.model
            )
            
        except Exception as e:
            self.state = AgentState.ERROR
            elapsed = (time.time() - start_time) * 1000
            
            return AgentResponse(
                answer="",
                steps=self.current_steps,
                total_time_ms=elapsed,
                model=self.model,
                success=False,
                error=str(e)
            )
    
    def _execute_step(self, question: str, step_num: int) -> ThoughtStep:
        """Execute a single reasoning step."""
        # Build history from previous steps
        history = self._format_history()
        
        # Build prompt
        system_prompt = REACT_SYSTEM_PROMPT.format(
            tool_descriptions=self.registry.get_tool_descriptions()
        )
        
        user_prompt = REACT_USER_TEMPLATE.format(
            question=question,
            history=history if history else "(No previous steps)"
        )
        
        # Get LLM response
        self.state = AgentState.THINKING
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=1024
        )
        
        response_text = response.choices[0].message.content.strip()
        
        # Parse response
        return self._parse_response(response_text, step_num)
    
    def _parse_response(self, response: str, step_num: int) -> ThoughtStep:
        """Parse LLM response into a ThoughtStep."""
        thought = ""
        action = None
        action_input = None
        observation = None
        is_final = False
        
        # Extract thought
        thought_match = re.search(r'Thought:\s*(.+?)(?=Action:|Final Answer:|$)', response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()
        
        # Check for final answer
        final_match = re.search(r'Final Answer:\s*(.+?)$', response, re.DOTALL)
        if final_match:
            observation = final_match.group(1).strip()
            is_final = True
            return ThoughtStep(
                step_number=step_num,
                thought=thought,
                observation=observation,
                is_final=True
            )
        
        # Extract action
        action_match = re.search(r'Action:\s*(\w+)', response)
        if action_match:
            action = action_match.group(1).strip()
        
        # Extract action input
        input_match = re.search(r'Action Input:\s*(\{.+?\})', response, re.DOTALL)
        if input_match:
            try:
                action_input = json.loads(input_match.group(1))
            except json.JSONDecodeError:
                # Try to fix common JSON issues
                input_str = input_match.group(1)
                input_str = input_str.replace("'", '"')
                try:
                    action_input = json.loads(input_str)
                except:
                    action_input = {"raw": input_match.group(1)}
        
        # Execute action if we have one
        if action:
            self.state = AgentState.ACTING
            result = self.registry.execute(action, **(action_input or {}))
            
            self.state = AgentState.OBSERVING
            observation = str(result)
        
        return ThoughtStep(
            step_number=step_num,
            thought=thought,
            action=action,
            action_input=action_input,
            observation=observation,
            is_final=is_final
        )
    
    def _format_history(self) -> str:
        """Format previous steps as history for the prompt."""
        if not self.current_steps:
            return ""
        
        lines = []
        for step in self.current_steps:
            lines.append(f"Thought: {step.thought}")
            if step.action:
                lines.append(f"Action: {step.action}")
                lines.append(f"Action Input: {json.dumps(step.action_input)}")
            if step.observation:
                # Truncate long observations
                obs = step.observation[:1000] + "..." if len(step.observation) > 1000 else step.observation
                lines.append(f"Observation: {obs}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _synthesize_answer(self, question: str) -> str:
        """Synthesize an answer from gathered information when max steps reached."""
        # Collect all observations
        observations = []
        for step in self.current_steps:
            if step.observation:
                observations.append(step.observation)
        
        if not observations:
            return "I was unable to find enough information to answer your question."
        
        # Ask LLM to synthesize
        prompt = f"""Based on the following information gathered, provide a concise answer to the question.

Question: {question}

Information gathered:
{chr(10).join(observations)}

Provide a direct, helpful answer:"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=512
        )
        
        return response.choices[0].message.content.strip()
    
    def stream_run(self, question: str) -> Generator[dict, None, AgentResponse]:
        """
        Run the agent with streaming updates.
        
        Yields status updates as the agent works.
        
        Args:
            question: The user's question
            
        Yields:
            Dict with status updates
            
        Returns:
            Final AgentResponse
        """
        start_time = time.time()
        self.state = AgentState.THINKING
        self.current_steps = []
        
        yield {"type": "start", "question": question}
        
        try:
            for step_num in range(1, self.max_steps + 1):
                yield {"type": "thinking", "step": step_num}
                
                step = self._execute_step(question, step_num)
                self.current_steps.append(step)
                
                yield {
                    "type": "step",
                    "step_number": step_num,
                    "thought": step.thought,
                    "action": step.action,
                    "action_input": step.action_input,
                    "observation": step.observation
                }
                
                if step.is_final:
                    self.state = AgentState.FINISHED
                    elapsed = (time.time() - start_time) * 1000
                    
                    response = AgentResponse(
                        answer=step.observation or step.thought,
                        steps=self.current_steps,
                        total_time_ms=elapsed,
                        model=self.model
                    )
                    
                    yield {"type": "finished", "answer": response.answer}
                    return response
            
            # Max steps reached
            self.state = AgentState.FINISHED
            elapsed = (time.time() - start_time) * 1000
            final_answer = self._synthesize_answer(question)
            
            response = AgentResponse(
                answer=final_answer,
                steps=self.current_steps,
                total_time_ms=elapsed,
                model=self.model
            )
            
            yield {"type": "finished", "answer": response.answer}
            return response
            
        except Exception as e:
            self.state = AgentState.ERROR
            elapsed = (time.time() - start_time) * 1000
            
            yield {"type": "error", "error": str(e)}
            
            return AgentResponse(
                answer="",
                steps=self.current_steps,
                total_time_ms=elapsed,
                model=self.model,
                success=False,
                error=str(e)
            )


class AgentWithKnowledge(ReActAgent):
    """
    ReAct Agent with pre-loaded knowledge base.
    
    Extends the base agent to automatically set up
    the knowledge base tool with Endee.
    """
    
    def __init__(
        self,
        index_name: str = "agent_knowledge_base",
        endee_host: str = "http://localhost:8080",
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.index_name = index_name
        self.endee_host = endee_host
        
        # Get or create knowledge base tool
        kb_tool = self.registry.get("search_knowledge_base")
        if kb_tool and isinstance(kb_tool, KnowledgeBaseTool):
            self.kb_tool = kb_tool
            self.kb_tool.index_name = index_name
        else:
            self.kb_tool = KnowledgeBaseTool(
                index_name=index_name,
                endee_host=endee_host
            )
            self.registry.register(self.kb_tool)
    
    def load_knowledge(self, chunks: list[dict]) -> None:
        """Load knowledge chunks for retrieval."""
        self.kb_tool.load_knowledge(chunks)
    
    def ingest_documents(
        self,
        docs_path: str,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ) -> int:
        """
        Ingest documents from a directory into the knowledge base.
        
        Args:
            docs_path: Path to directory with documents
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            
        Returns:
            Number of chunks ingested
        """
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        
        from shared.endee_client import EndeeClient
        from shared.embeddings import EmbeddingService
        
        # Initialize
        client = EndeeClient(self.endee_host)
        embedder = EmbeddingService()
        
        # Create index
        client.create_index(
            index_name=self.index_name,
            dimension=embedder.dimension,
            space_type="cosine"
        )
        
        # Load and chunk documents
        chunks = []
        docs_path = Path(docs_path)
        
        for file_path in docs_path.glob("**/*.md"):
            content = file_path.read_text(encoding="utf-8")
            title = file_path.stem.replace("_", " ").title()
            
            # Simple chunking
            words = content.split()
            for i in range(0, len(words), chunk_size - chunk_overlap):
                chunk_words = words[i:i + chunk_size]
                chunk_text = " ".join(chunk_words)
                
                chunks.append({
                    "id": len(chunks),
                    "content": chunk_text,
                    "source": title,
                    "file": str(file_path)
                })
        
        if not chunks:
            return 0
        
        # Generate embeddings
        embeddings = embedder.embed_batch([c["content"] for c in chunks])
        
        # Insert into Endee
        vectors = [
            {"id": chunk["id"], "vector": emb}
            for chunk, emb in zip(chunks, embeddings)
        ]
        
        client.insert_vectors(self.index_name, vectors)
        
        # Store chunks for retrieval
        self.kb_tool.load_knowledge(chunks)
        
        return len(chunks)
