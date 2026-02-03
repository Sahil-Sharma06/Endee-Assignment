# Prompt Engineering Guide

Prompt engineering is the practice of designing and optimizing inputs to large language models to achieve desired outputs. It's a crucial skill for effectively using AI systems.

## What is Prompt Engineering?

Prompt engineering involves:
- Crafting effective instructions for LLMs
- Structuring inputs for optimal responses
- Iterating to improve output quality
- Understanding model capabilities and limitations

## Why Prompt Engineering Matters

- Models follow instructions literally
- Small changes can dramatically affect output
- Good prompts save time and tokens
- Essential for building AI applications

## Basic Prompting Techniques

### Be Specific and Clear

❌ Bad: "Write about dogs"
✅ Good: "Write a 200-word article about the health benefits of owning a dog, focusing on mental health and physical activity"

### Provide Context

❌ Bad: "Summarize this"
✅ Good: "You are a technical writer. Summarize the following research paper for a non-technical audience, highlighting key findings and practical implications"

### Specify the Format

❌ Bad: "List some ideas"
✅ Good: "Provide 5 ideas in a numbered list, with each idea being 1-2 sentences"

### Set the Tone

"Respond in a professional, formal tone suitable for a business email"
"Explain this concept as if talking to a 10-year-old"

## Advanced Prompting Techniques

### Zero-Shot Prompting

Ask directly without examples:
```
Classify the sentiment of this review as positive, negative, or neutral:
"The product arrived on time and works perfectly. Very satisfied!"
```

### Few-Shot Prompting

Provide examples first:
```
Classify the sentiment:

Review: "Terrible quality, broke after one day" → Negative
Review: "It's okay, nothing special" → Neutral
Review: "Absolutely love it! Best purchase ever!" → Positive
Review: "The shipping was slow but the product is decent" → ???
```

### Chain-of-Thought (CoT)

Ask the model to reason step-by-step:
```
Solve this problem step by step:

A farmer has 15 apples. He gives 3 apples to each of his 4 neighbors. 
How many apples does he have left?

Let's think through this step by step:
```

### Self-Consistency

Generate multiple reasoning paths and take the majority answer:
1. Ask the same question multiple times
2. Collect different reasoning chains
3. Choose the most common final answer

### ReAct (Reasoning + Acting)

Combine reasoning with actions:
```
Question: What is the population of the capital of France?

Thought: I need to find the capital of France first.
Action: Search for "capital of France"
Observation: The capital of France is Paris.

Thought: Now I need to find the population of Paris.
Action: Search for "population of Paris"
Observation: Paris has a population of about 2.1 million.

Answer: The population of Paris, the capital of France, is approximately 2.1 million.
```

## Prompt Templates for Common Tasks

### Summarization
```
Summarize the following text in [X] sentences/words.
Focus on the main points and key takeaways.
Use clear, concise language.

Text: [INPUT]

Summary:
```

### Question Answering
```
Answer the question based only on the provided context.
If the answer is not in the context, say "I don't have enough information."

Context: [CONTEXT]

Question: [QUESTION]

Answer:
```

### Code Generation
```
Write a [LANGUAGE] function that [DESCRIPTION].

Requirements:
- [REQUIREMENT 1]
- [REQUIREMENT 2]

Include comments explaining the code.
```

### Classification
```
Classify the following text into one of these categories: [CATEGORIES]

Text: [INPUT]

Category:
```

## System Prompts

System prompts set the overall behavior:

```
You are a helpful customer service agent for TechCorp.
You are friendly, professional, and knowledgeable about our products.
If you don't know something, offer to connect the customer with a human agent.
Never make up information about products or policies.
```

## RAG-Specific Prompting

For retrieval-augmented generation:

```
You are a helpful assistant that answers questions based on the provided context.

Instructions:
- Answer using ONLY the information from the context
- If the context doesn't contain the answer, say so
- Cite your sources when possible
- Be concise but comprehensive

Context:
[RETRIEVED_CHUNKS]

Question: [USER_QUESTION]

Answer:
```

## Common Mistakes to Avoid

1. **Being too vague**: "Help me with this code"
2. **Overloading**: Too many instructions at once
3. **Assuming knowledge**: Not providing necessary context
4. **Ignoring format**: Not specifying output structure
5. **Not iterating**: Giving up after first attempt

## Prompt Optimization Tips

1. **Start simple**, add complexity as needed
2. **Test with diverse inputs**
3. **Use delimiters** (```, """, ###) to separate sections
4. **Put important instructions at the beginning and end**
5. **Ask the model to verify** its own outputs
6. **Use positive instructions** ("Do X" vs "Don't do Y")

## Evaluating Prompts

Consider:
- **Accuracy**: Is the output correct?
- **Relevance**: Does it address the task?
- **Completeness**: Is anything missing?
- **Format**: Is the structure right?
- **Consistency**: Same quality across inputs?

## Tools for Prompt Engineering

- **Prompt playgrounds**: OpenAI, Anthropic, Groq
- **LangChain**: Prompt templates and chains
- **Promptfoo**: Prompt testing framework
- **Weights & Biases**: Experiment tracking
