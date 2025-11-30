"""
LangGraph Workflow

Main state graph orchestrating all agents for Kaggle competition workflow.
"""

from typing import Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import KaggleAgentState
from agents.competition_analyzer import competition_analyzer_node
from agents.model_strategy_agent import model_strategy_node
from agents.performance_analyzer import performance_analyzer_node, decide_next_action
from tools.kaggle_tools import download_competition_data_tool, submit_predictions_tool
from tools.data_tools import analyze_dataset_tool, preprocess_data_tool
from tools.ml_tools import train_model_tool, cross_validate_model_tool, generate_predictions_tool

import json
from pathlib import Path


def download_data_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Download competition data."""
    competition_id = state["competition_id"]
    download_path = str(Path.cwd() / "data" / competition_id / "raw")
    
    result = download_competition_data_tool.invoke({
        "competition_id": competition_id,
        "download_path": download_path
    })
    
    result_dict = json.loads(result)
    state["data_downloaded"] = result_dict.get("success", False)
    
    if not state["data_downloaded"]:
        state["errors"].append(f"Data download failed: {result_dict.get('error')}")
    
    return state


def analyze_data_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze downloaded data."""
    competition_id = state["competition_id"]
    data_dir = Path.cwd() / "data" / competition_id / "raw"
    
    # Find train file
    train_files = list(data_dir.glob("*train*.csv"))
    if not train_files:
        state["errors"].append("No training file found")
        return state
    
    train_file = str(train_files[0])
    
    result = analyze_dataset_tool.invoke({"data_path": train_file})
    result_dict = json.loads(result)
    
    state["data_summary"] = result_dict
    
    return state


def preprocess_data_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Preprocess data."""
    competition_id = state["competition_id"]
    data_dir = Path.cwd() / "data" / competition_id
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    
    # Find train and test files
    train_files = list(raw_dir.glob("*train*.csv"))
    test_files = list(raw_dir.glob("*test*.csv"))
    
    if not train_files or not test_files:
        state["errors"].append("Missing train or test files")
        return state
    
    # Infer target column from data summary
    columns = state.get("data_summary", {}).get("columns", [])
    target_column = columns[-1] if columns else "target"  # Assume last column
    
    # Preprocess train data
    train_result = preprocess_data_tool.invoke({
        "input_path": str(train_files[0]),
        "output_path": str(processed_dir / "train.parquet"),
        "target_column": target_column
    })
    
    # Preprocess test data
    test_result = preprocess_data_tool.invoke({
        "input_path": str(test_files[0]),
        "output_path": str(processed_dir / "test.parquet"),
        "target_column": None
    })
    
    state["data_processed"] = True
    
    return state


def train_models_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Train selected models."""
    competition_id = state["competition_id"]
    data_path = str(Path.cwd() / "data" / competition_id / "processed" / "train.parquet")
    models_dir = Path.cwd() / "models" / competition_id
    models_dir.mkdir(parents=True, exist_ok=True)
    
    selected_models = state.get("selected_models", ["lightgbm"])
    
    # Infer target column
    columns = state.get("data_summary", {}).get("columns", [])
    target_column = columns[-1] if columns else "target"
    
    training_results = {}
    best_score = -float('inf')
    best_model = None
    
    for model_type in selected_models[:3]:  # Limit to 3 models
        # Cross-validate
        cv_result = cross_validate_model_tool.invoke({
            "data_path": data_path,
            "target_column": target_column,
            "model_type": model_type,
            "model_params": "{}",
            "n_folds": 5
        })
        
        cv_dict = json.loads(cv_result)
        
        if cv_dict.get("success"):
            mean_score = cv_dict.get("mean_score", 0)
            training_results[model_type] = cv_dict
            
            if mean_score > best_score:
                best_score = mean_score
                best_model = model_type
    
    # Train best model on full data
    if best_model:
        train_result = train_model_tool.invoke({
            "data_path": data_path,
            "target_column": target_column,
            "model_type": best_model,
            "model_params": "{}",
            "output_path": str(models_dir / "best_model.pkl")
        })
    
    state["training_results"] = training_results
    state["best_model"] = best_model
    state["best_cv_score"] = best_score
    state["model_trained"] = True
    
    return state


def submit_predictions_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate and submit predictions."""
    competition_id = state["competition_id"]
    models_dir = Path.cwd() / "models" / competition_id
    data_dir = Path.cwd() / "data" / competition_id
    
    # Generate predictions
    pred_result = generate_predictions_tool.invoke({
        "model_path": str(models_dir / "best_model.pkl"),
        "test_data_path": str(data_dir / "processed" / "test.parquet"),
        "output_path": str(data_dir / "submissions" / "submission.csv")
    })
    
    pred_dict = json.loads(pred_result)
    
    if pred_dict.get("success"):
        submission_path = pred_dict["output_path"]
        
        # Submit to Kaggle
        submit_result = submit_predictions_tool.invoke({
            "competition_id": competition_id,
            "submission_file": submission_path,
            "message": f"LangGraph Agent: {state['best_model']} CV={state['best_cv_score']:.4f}"
        })
        
        submit_dict = json.loads(submit_result)
        state["submission_ready"] = submit_dict.get("success", False)
        state["submission_path"] = submission_path
    
    return state


def human_review_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """Pause for human review."""
    # In a real implementation, this would wait for user input
    # For now, we'll just mark it
    state["human_approved"] = False
    return state


def create_kaggle_workflow() -> StateGraph:
    """
    Create the LangGraph workflow for Kaggle competitions.
    
    Returns:
        Compiled StateGraph
    """
    # Create graph
    workflow = StateGraph(KaggleAgentState)
    
    # Add nodes
    workflow.add_node("analyze_competition", competition_analyzer_node)
    workflow.add_node("download_data", download_data_node)
    workflow.add_node("analyze_data", analyze_data_node)
    workflow.add_node("preprocess_data", preprocess_data_node)
    workflow.add_node("select_models", model_strategy_node)
    workflow.add_node("train_models", train_models_node)
    workflow.add_node("analyze_performance", performance_analyzer_node)
    workflow.add_node("submit_predictions", submit_predictions_node)
    workflow.add_node("human_review", human_review_node)
    
    # Set entry point
    workflow.set_entry_point("analyze_competition")
    
    # Add edges
    workflow.add_edge("analyze_competition", "download_data")
    workflow.add_edge("download_data", "analyze_data")
    workflow.add_edge("analyze_data", "preprocess_data")
    workflow.add_edge("preprocess_data", "select_models")
    workflow.add_edge("select_models", "train_models")
    workflow.add_edge("train_models", "analyze_performance")
    workflow.add_edge("submit_predictions", "analyze_performance")
    workflow.add_edge("human_review", "submit_predictions")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "analyze_performance",
        decide_next_action,
        {
            "engineer_features": "preprocess_data",
            "select_models": "select_models",
            "submit_predictions": "submit_predictions",
            "human_review": "human_review",
            "END": END
        }
    )
    
    # Compile with checkpointer for persistence
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app


def run_workflow(competition_id: str, config: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Run the Kaggle workflow for a competition.
    
    Args:
        competition_id: Kaggle competition ID
        config: Optional configuration
        
    Returns:
        Final state
    """
    # Create workflow
    app = create_kaggle_workflow()
    
    # Initialize state
    initial_state = {
        "competition_id": competition_id,
        "competition_description": "",
        "competition_type": "",
        "evaluation_metric": "",
        "deadline": "",
        "days_remaining": 30,
        "messages": [],
        "data_summary": {},
        "data_quality_issues": [],
        "feature_suggestions": [],
        "data_downloaded": False,
        "data_processed": False,
        "modeling_strategy": "",
        "selected_models": [],
        "feature_engineering_plan": "",
        "cv_strategy": "stratified",
        "training_results": {},
        "cv_scores": {},
        "best_model": "",
        "best_cv_score": 0.0,
        "model_trained": False,
        "submission_ready": False,
        "submission_path": None,
        "submission_message": "",
        "lb_score": None,
        "lb_rank": None,
        "next_action": "",
        "reasoning": "",
        "iteration_count": 0,
        "human_feedback": None,
        "human_approved": False,
        "errors": [],
        "warnings": []
    }
    
    # Run workflow
    final_state = None
    for state in app.stream(initial_state, config={"configurable": {"thread_id": competition_id}}):
        final_state = state
        print(f"\n{'='*80}")
        print(f"Current Node: {list(state.keys())[0] if state else 'Unknown'}")
        print(f"{'='*80}")
    
    return final_state
