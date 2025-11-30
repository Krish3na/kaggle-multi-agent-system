"""
LLM Utilities

Helper functions for working with LLMs in the agent system.
"""

import os
from typing import Optional, List
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def get_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.7,
    **kwargs
) -> BaseChatModel:
    """
    Initialize and return configured LLM.
    
    Args:
        provider: LLM provider ('openai' or 'anthropic')
        model: Model name
        temperature: Sampling temperature
        **kwargs: Additional model parameters
        
    Returns:
        Configured LLM instance
    """
    # Get from environment if not specified
    if provider is None:
        provider = os.getenv('LLM_PROVIDER', 'openai')
    
    if model is None:
        model = os.getenv('LLM_MODEL', 'gpt-4-turbo')
    
    if provider == 'openai':
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            **kwargs
        )
    elif provider == 'anthropic':
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            **kwargs
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


def create_agent_with_tools(
    llm: BaseChatModel,
    tools: List[BaseTool],
    system_prompt: str,
    agent_name: str = "Agent"
) -> AgentExecutor:
    """
    Create a ReAct agent with tools.
    
    Args:
        llm: Language model
        tools: List of tools available to agent
        system_prompt: System prompt defining agent behavior
        agent_name: Name of the agent
        
    Returns:
        AgentExecutor instance
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    agent = create_react_agent(llm, tools, prompt)
    
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10,
        return_intermediate_steps=True
    )


def format_agent_prompt(
    role: str,
    task: str,
    context: dict,
    guidelines: Optional[List[str]] = None
) -> str:
    """
    Format a prompt for an agent.
    
    Args:
        role: Agent's role description
        task: Specific task to perform
        context: Relevant context information
        guidelines: Optional list of guidelines
        
    Returns:
        Formatted prompt string
    """
    prompt_parts = [
        f"You are a {role}.",
        "",
        f"Task: {task}",
        "",
        "Context:",
    ]
    
    for key, value in context.items():
        prompt_parts.append(f"- {key}: {value}")
    
    if guidelines:
        prompt_parts.append("")
        prompt_parts.append("Guidelines:")
        for guideline in guidelines:
            prompt_parts.append(f"- {guideline}")
    
    return "\n".join(prompt_parts)


def parse_llm_json_response(response: str) -> dict:
    """
    Parse JSON from LLM response, handling markdown code blocks.
    
    Args:
        response: LLM response string
        
    Returns:
        Parsed JSON dictionary
    """
    import json
    import re
    
    # Try to extract JSON from markdown code blocks
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
    if json_match:
        response = json_match.group(1)
    
    # Remove any leading/trailing whitespace
    response = response.strip()
    
    try:
        return json.loads(response)
    except json.JSONDecodeError as e:
        # Try to find JSON object in the response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        raise ValueError(f"Could not parse JSON from response: {e}")


def estimate_tokens(text: str) -> int:
    """
    Rough estimate of token count.
    
    Args:
        text: Input text
        
    Returns:
        Estimated token count
    """
    # Rough approximation: 1 token ≈ 4 characters
    return len(text) // 4


def estimate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = "gpt-4-turbo"
) -> float:
    """
    Estimate API cost for a request.
    
    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        model: Model name
        
    Returns:
        Estimated cost in USD
    """
    # Pricing as of 2024 (approximate)
    pricing = {
        "gpt-4-turbo": {"input": 0.01 / 1000, "output": 0.03 / 1000},
        "gpt-3.5-turbo": {"input": 0.0005 / 1000, "output": 0.0015 / 1000},
        "claude-3-5-sonnet-20241022": {"input": 0.003 / 1000, "output": 0.015 / 1000},
    }
    
    if model not in pricing:
        # Default to GPT-4 pricing
        model = "gpt-4-turbo"
    
    input_cost = input_tokens * pricing[model]["input"]
    output_cost = output_tokens * pricing[model]["output"]
    
    return input_cost + output_cost
