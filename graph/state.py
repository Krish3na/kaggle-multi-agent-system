"""
LangGraph State Schema

Defines the state that flows through the agent workflow.
"""

from typing import TypedDict, List, Dict, Any, Annotated, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class KaggleAgentState(TypedDict):
    """
    State for Kaggle competition workflow.
    
    This state is passed between all agents in the graph and contains
    all information needed for decision-making and execution.
    """
    
    # Competition Information
    competition_id: str
    competition_description: str
    competition_type: str  # tabular, image, nlp, timeseries, other
    evaluation_metric: str
    deadline: str
    days_remaining: int
    
    # Agent Communication (LangGraph message passing)
    messages: Annotated[List[BaseMessage], add_messages]
    
    # Data Analysis
    data_summary: Dict[str, Any]
    data_quality_issues: List[str]
    feature_suggestions: List[str]
    data_downloaded: bool
    data_processed: bool
    
    # Strategy and Planning
    modeling_strategy: str
    selected_models: List[str]
    feature_engineering_plan: str
    cv_strategy: str  # stratified, grouped, timeseries, etc.
    
    # Training Results
    training_results: Dict[str, Any]
    cv_scores: Dict[str, float]
    best_model: str
    best_cv_score: float
    model_trained: bool
    
    # Submission
    submission_ready: bool
    submission_path: Optional[str]
    submission_message: str
    lb_score: Optional[float]
    lb_rank: Optional[int]
    
    # Decision Making
    next_action: str  # retrain, submit, optimize, stop, human_review
    reasoning: str
    iteration_count: int
    
    # Human Feedback
    human_feedback: Optional[str]
    human_approved: bool
    
    # Error Handling
    errors: List[str]
    warnings: List[str]
