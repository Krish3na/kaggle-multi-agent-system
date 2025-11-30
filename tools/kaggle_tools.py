"""
Kaggle API Tools

LangChain tools for interacting with Kaggle API.
"""

import subprocess
import json
from pathlib import Path
from typing import Optional, Dict, Any
from langchain_core.tools import tool


@tool
def get_competition_info_tool(competition_id: str) -> str:
    """
    Get detailed information about a Kaggle competition.
    
    Args:
        competition_id: The Kaggle competition ID (e.g., 'playground-series-s4e12')
        
    Returns:
        JSON string with competition information including description, deadline, and metric
    """
    try:
        # Get competition metadata
        result = subprocess.run(
            ['kaggle', 'competitions', 'list', '-s', competition_id, '--csv'],
            capture_output=True,
            text=True,
            check=True
        )
        
        lines = result.stdout.strip().split('\n')
        if len(lines) < 2:
            return json.dumps({"error": f"Competition {competition_id} not found"})
        
        header = lines[0].split(',')
        values = lines[1].split(',')
        comp_info = dict(zip(header, values))
        
        # Try to get competition description from files
        try:
            desc_result = subprocess.run(
                ['kaggle', 'competitions', 'files', '-c', competition_id],
                capture_output=True,
                text=True,
                check=False
            )
            comp_info['files'] = desc_result.stdout if desc_result.returncode == 0 else "N/A"
        except:
            comp_info['files'] = "N/A"
        
        return json.dumps(comp_info, indent=2)
        
    except subprocess.CalledProcessError as e:
        return json.dumps({"error": f"Failed to get competition info: {e.stderr}"})
    except Exception as e:
        return json.dumps({"error": f"Unexpected error: {str(e)}"})


@tool
def download_competition_data_tool(competition_id: str, download_path: str) -> str:
    """
    Download competition data from Kaggle.
    
    Args:
        competition_id: The Kaggle competition ID
        download_path: Absolute path where data should be downloaded
        
    Returns:
        JSON string with download status and file list
    """
    try:
        download_dir = Path(download_path)
        download_dir.mkdir(parents=True, exist_ok=True)
        
        # Download competition files
        result = subprocess.run(
            ['kaggle', 'competitions', 'download', '-c', competition_id, '-p', str(download_dir)],
            capture_output=True,
            text=True,
            check=True
        )
        
        # Unzip files
        import zipfile
        for zip_file in download_dir.glob("*.zip"):
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(download_dir)
        
        # List downloaded files
        files = [f.name for f in download_dir.iterdir()]
        
        return json.dumps({
            "success": True,
            "download_path": str(download_dir),
            "files": files,
            "message": result.stdout
        }, indent=2)
        
    except subprocess.CalledProcessError as e:
        return json.dumps({"success": False, "error": f"Download failed: {e.stderr}"})
    except Exception as e:
        return json.dumps({"success": False, "error": f"Unexpected error: {str(e)}"})


@tool
def get_leaderboard_tool(competition_id: str, show_top_n: int = 10) -> str:
    """
    Get current leaderboard for a competition.
    
    Args:
        competition_id: The Kaggle competition ID
        show_top_n: Number of top entries to show (default: 10)
        
    Returns:
        JSON string with leaderboard information
    """
    try:
        result = subprocess.run(
            ['kaggle', 'competitions', 'leaderboard', '-c', competition_id, '--show', '--csv'],
            capture_output=True,
            text=True,
            check=True
        )
        
        lines = result.stdout.strip().split('\n')
        if len(lines) < 2:
            return json.dumps({"error": "No leaderboard data available"})
        
        header = lines[0].split(',')
        leaderboard = []
        
        for line in lines[1:show_top_n+1]:
            values = line.split(',')
            entry = dict(zip(header, values))
            leaderboard.append(entry)
        
        return json.dumps({
            "total_teams": len(lines) - 1,
            "top_entries": leaderboard
        }, indent=2)
        
    except subprocess.CalledProcessError as e:
        return json.dumps({"error": f"Failed to get leaderboard: {e.stderr}"})
    except Exception as e:
        return json.dumps({"error": f"Unexpected error: {str(e)}"})


@tool
def submit_predictions_tool(
    competition_id: str,
    submission_file: str,
    message: str
) -> str:
    """
    Submit predictions to a Kaggle competition.
    
    Args:
        competition_id: The Kaggle competition ID
        submission_file: Absolute path to the submission CSV file
        message: Submission message/description
        
    Returns:
        JSON string with submission status
    """
    try:
        result = subprocess.run(
            [
                'kaggle', 'competitions', 'submit',
                '-c', competition_id,
                '-f', submission_file,
                '-m', message
            ],
            capture_output=True,
            text=True,
            check=True
        )
        
        return json.dumps({
            "success": True,
            "message": result.stdout,
            "submission_file": submission_file
        }, indent=2)
        
    except subprocess.CalledProcessError as e:
        return json.dumps({"success": False, "error": f"Submission failed: {e.stderr}"})
    except Exception as e:
        return json.dumps({"success": False, "error": f"Unexpected error: {str(e)}"})


@tool
def get_submission_status_tool(competition_id: str) -> str:
    """
    Get status of recent submissions for a competition.
    
    Args:
        competition_id: The Kaggle competition ID
        
    Returns:
        JSON string with submission history and scores
    """
    try:
        result = subprocess.run(
            ['kaggle', 'competitions', 'submissions', '-c', competition_id, '--csv'],
            capture_output=True,
            text=True,
            check=True
        )
        
        lines = result.stdout.strip().split('\n')
        if len(lines) < 2:
            return json.dumps({"submissions": [], "message": "No submissions yet"})
        
        header = lines[0].split(',')
        submissions = []
        
        for line in lines[1:]:
            values = line.split(',')
            submission = dict(zip(header, values))
            submissions.append(submission)
        
        return json.dumps({
            "total_submissions": len(submissions),
            "submissions": submissions
        }, indent=2)
        
    except subprocess.CalledProcessError as e:
        return json.dumps({"error": f"Failed to get submissions: {e.stderr}"})
    except Exception as e:
        return json.dumps({"error": f"Unexpected error: {str(e)}"})
