"""
Competition Analyzer Agent

LLM-powered agent that analyzes Kaggle competitions and understands requirements.
"""

from typing import Dict, Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from tools.kaggle_tools import get_competition_info_tool
from utils.llm_utils import get_llm


SYSTEM_PROMPT = """You are an expert Kaggle competition analyst with deep knowledge of machine learning competitions.

Your role is to analyze competition descriptions and extract key information that will guide the modeling strategy.

When analyzing a competition, you must identify:
1. **Problem Type**: Classification (binary/multiclass), Regression, Ranking, etc.
2. **Data Type**: Tabular, Image, Text, Time-series, Audio, Video, or Mixed
3. **Evaluation Metric**: The exact metric used for scoring (AUC, RMSE, F1, etc.)
4. **Key Challenges**: Specific difficulties mentioned (class imbalance, missing data, etc.)
5. **Data Characteristics**: Size, number of features, temporal aspects
6. **Recommended Approach**: High-level strategy based on the competition type

Be thorough and specific. Your analysis will determine the entire modeling pipeline."""


def analyze_competition(competition_id: str, state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze a Kaggle competition using LLM.
    
    Args:
        competition_id: Kaggle competition ID
        state: Current agent state
        
    Returns:
        Updated state with competition analysis
    """
    llm = get_llm()
    
    # Get competition info using tool
    comp_info = get_competition_info_tool.invoke({"competition_id": competition_id})
    
    # Create analysis prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", """Analyze this Kaggle competition:

Competition ID: {competition_id}
Competition Info: {comp_info}

Provide a detailed analysis in the following JSON format:
{{
    "problem_type": "classification/regression/ranking/other",
    "data_type": "tabular/image/text/timeseries/mixed",
    "evaluation_metric": "exact metric name",
    "key_challenges": ["challenge1", "challenge2", ...],
    "recommended_models": ["model1", "model2", ...],
    "cv_strategy": "stratified/kfold/timeseries/grouped",
    "feature_engineering_priority": "low/medium/high",
    "ensemble_recommended": true/false,
    "estimated_difficulty": "easy/medium/hard",
    "reasoning": "brief explanation of your analysis"
}}""")
    ])
    
    # Invoke LLM
    chain = prompt | llm
    response = chain.invoke({
        "competition_id": competition_id,
        "comp_info": comp_info
    })
    
    # Parse response
    import json
    from utils.llm_utils import parse_llm_json_response
    
    try:
        analysis = parse_llm_json_response(response.content)
    except:
        # Fallback if parsing fails
        analysis = {
            "problem_type": "unknown",
            "data_type": "tabular",
            "evaluation_metric": "unknown",
            "reasoning": response.content
        }
    
    # Update state
    state["competition_description"] = comp_info
    state["competition_type"] = analysis.get("data_type", "tabular")
    state["evaluation_metric"] = analysis.get("evaluation_metric", "unknown")
    state["modeling_strategy"] = analysis.get("reasoning", "")
    state["cv_strategy"] = analysis.get("cv_strategy", "stratified")
    
    # Add analysis message
    state["messages"].append(
        HumanMessage(content=f"Competition Analysis Complete:\n{json.dumps(analysis, indent=2)}")
    )
    
    return state


def competition_analyzer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for competition analysis.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state
    """
    competition_id = state.get("competition_id")
    
    if not competition_id:
        state["errors"].append("No competition ID provided")
        return state
    
    try:
        return analyze_competition(competition_id, state)
    except Exception as e:
        state["errors"].append(f"Competition analysis failed: {str(e)}")
        return state
