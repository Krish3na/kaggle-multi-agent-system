"""
Performance Analyzer Agent

LLM-powered agent that analyzes results and makes decisions on next actions.
"""

import json
from typing import Dict, Any
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from utils.llm_utils import get_llm, parse_llm_json_response


SYSTEM_PROMPT = """You are an expert Kaggle competitor who analyzes model performance and makes strategic decisions.

Your role is to:
1. Compare CV scores vs Leaderboard scores to detect overfitting/underfitting
2. Analyze model performance trends
3. Decide on next actions (retrain, optimize, submit, stop)
4. Provide clear reasoning for decisions

Decision Guidelines:
- **Retrain**: If CV-LB difference > 0.1 or performance is poor
- **Optimize**: If models are good but can be improved
- **Submit**: If performance is satisfactory and stable
- **Human Review**: If uncertain or critical decision needed
- **Stop**: If deadline passed or max iterations reached

Be conservative and prioritize model reliability over aggressive optimization."""


def analyze_performance(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze performance and decide next action using LLM.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with decision
    """
    llm = get_llm()
    
    # Create analysis prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", """Analyze the current performance and decide next action:

**Competition**: {competition_id}
**Evaluation Metric**: {evaluation_metric}
**Days Remaining**: {days_remaining}

**Training Results**:
{training_results}

**Best Model**: {best_model}
**Best CV Score**: {best_cv_score}

**Submission Status**:
- Submitted: {submission_ready}
- LB Score: {lb_score}
- LB Rank: {lb_rank}

**Current Iteration**: {iteration_count}
**Max Iterations**: 3

Provide your decision in this JSON format:
{{
    "next_action": "retrain/optimize/submit/human_review/stop",
    "reasoning": "detailed explanation of your decision",
    "cv_lb_analysis": "analysis of CV vs LB scores",
    "performance_status": "excellent/good/average/poor",
    "confidence": "high/medium/low",
    "recommendations": ["specific action 1", "specific action 2", ...],
    "estimated_improvement": "potential score improvement if actions taken"
}}""")
    ])
    
    # Invoke LLM
    chain = prompt | llm
    response = chain.invoke({
        "competition_id": state.get("competition_id", "unknown"),
        "evaluation_metric": state.get("evaluation_metric", "unknown"),
        "days_remaining": state.get("days_remaining", 0),
        "training_results": json.dumps(state.get("training_results", {}), indent=2),
        "best_model": state.get("best_model", "none"),
        "best_cv_score": state.get("best_cv_score", 0),
        "submission_ready": state.get("submission_ready", False),
        "lb_score": state.get("lb_score", "N/A"),
        "lb_rank": state.get("lb_rank", "N/A"),
        "iteration_count": state.get("iteration_count", 0)
    })
    
    # Parse response
    try:
        analysis = parse_llm_json_response(response.content)
        
        state["next_action"] = analysis.get("next_action", "stop")
        state["reasoning"] = analysis.get("reasoning", "")
        
        # Add analysis message
        state["messages"].append(
            HumanMessage(content=f"Performance Analysis:\n{json.dumps(analysis, indent=2)}")
        )
        
    except Exception as e:
        # Fallback decision
        if state.get("iteration_count", 0) >= 3:
            state["next_action"] = "stop"
        elif not state.get("submission_ready"):
            state["next_action"] = "submit"
        else:
            state["next_action"] = "stop"
        
        state["warnings"].append(f"Performance analysis parsing failed: {str(e)}")
    
    return state


def performance_analyzer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for performance analysis.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state
    """
    try:
        return analyze_performance(state)
    except Exception as e:
        state["errors"].append(f"Performance analysis failed: {str(e)}")
        state["next_action"] = "stop"
        return state


def decide_next_action(state: Dict[str, Any]) -> str:
    """
    Routing function for conditional edges.
    
    Args:
        state: Current graph state
        
    Returns:
        Next node name
    """
    action = state.get("next_action", "stop")
    
    # Map actions to node names
    action_map = {
        "retrain": "engineer_features",
        "optimize": "select_models",
        "submit": "submit_predictions",
        "human_review": "human_review",
        "stop": "END"
    }
    
    return action_map.get(action, "END")
