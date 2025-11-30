"""
Model Strategy Agent

LLM-powered agent that selects appropriate models and hyperparameters.
"""

import json
from typing import Dict, Any, List
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from utils.llm_utils import get_llm, parse_llm_json_response


SYSTEM_PROMPT = """You are an expert machine learning engineer specializing in Kaggle competitions.

Your role is to select the best models and hyperparameters based on the competition characteristics.

Consider:
1. **Problem Type**: Different models excel at different tasks
2. **Data Size**: Large datasets may need different approaches than small ones
3. **Feature Count**: High-dimensional data requires specific techniques
4. **Evaluation Metric**: Some models optimize certain metrics better
5. **Training Time**: Balance performance with computational constraints

Recommend 2-4 models in priority order, with specific hyperparameter ranges for each."""


def select_models(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Select models using LLM based on competition analysis.
    
    Args:
        state: Current agent state
        
    Returns:
        Updated state with model selections
    """
    llm = get_llm()
    
    # Create prompt with competition context
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", """Based on this competition analysis, recommend models and hyperparameters:

**Competition Type**: {competition_type}
**Problem Type**: {problem_type}
**Evaluation Metric**: {evaluation_metric}
**Data Summary**: {data_summary}
**Modeling Strategy**: {modeling_strategy}

Provide recommendations in this JSON format:
{{
    "recommended_models": [
        {{
            "model_type": "lightgbm/xgboost/catboost/random_forest/logistic/ridge",
            "priority": 1,
            "hyperparameters": {{
                "param1": value,
                "param2": value
            }},
            "reasoning": "why this model is suitable"
        }}
    ],
    "ensemble_strategy": "stacking/blending/voting/none",
    "expected_cv_score": "estimated score range",
    "training_order": ["model1", "model2", ...],
    "reasoning": "overall strategy explanation"
}}""")
    ])
    
    # Invoke LLM
    chain = prompt | llm
    response = chain.invoke({
        "competition_type": state.get("competition_type", "unknown"),
        "problem_type": state.get("modeling_strategy", "unknown"),
        "evaluation_metric": state.get("evaluation_metric", "unknown"),
        "data_summary": json.dumps(state.get("data_summary", {})),
        "modeling_strategy": state.get("modeling_strategy", "")
    })
    
    # Parse response
    try:
        recommendations = parse_llm_json_response(response.content)
        
        # Extract model list
        models = [m["model_type"] for m in recommendations.get("recommended_models", [])]
        state["selected_models"] = models
        
        # Store full recommendations for training
        state["model_recommendations"] = recommendations
        
        # Add message
        state["messages"].append(
            HumanMessage(content=f"Model Selection Complete:\n{json.dumps(recommendations, indent=2)}")
        )
        
    except Exception as e:
        # Fallback to default models
        state["selected_models"] = ["lightgbm", "xgboost", "catboost"]
        state["warnings"].append(f"Model selection parsing failed, using defaults: {str(e)}")
    
    return state


def model_strategy_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for model selection.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state
    """
    try:
        return select_models(state)
    except Exception as e:
        state["errors"].append(f"Model selection failed: {str(e)}")
        # Fallback
        state["selected_models"] = ["lightgbm"]
        return state
