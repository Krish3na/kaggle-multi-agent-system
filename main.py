"""
Kaggle Multi-Agent System (LangGraph Edition)

Main entry point for the intelligent Kaggle competition bot.
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from graph.workflow import create_kaggle_workflow, run_workflow
from utils.llm_utils import get_llm


def visualize_graph(output_path: str = "graph.png"):
    """
    Visualize the LangGraph workflow.
    
    Args:
        output_path: Path to save visualization
    """
    try:
        from PIL import Image
        import io
        
        app = create_kaggle_workflow()
        
        # Get graph visualization
        graph_image = app.get_graph().draw_mermaid_png()
        
        # Save to file
        with open(output_path, 'wb') as f:
            f.write(graph_image)
        
        print(f"✓ Graph visualization saved to {output_path}")
        
    except Exception as e:
        print(f"✗ Failed to visualize graph: {e}")
        print("  Install pygraphviz: pip install pygraphviz")


def test_llm_connection():
    """Test LLM API connection."""
    try:
        llm = get_llm()
        response = llm.invoke("Say 'Connection successful'")
        print(f"LLM Connection: {response.content}")
        return True
    except Exception as e:
        print(f"LLM Connection Failed: {e}")
        print("\nVerify:")
        print("  1. .env file exists with OPENAI_API_KEY or ANTHROPIC_API_KEY")
        print("  2. API key is valid")
        print("  3. Internet connection is active")
        return False


def run_competition(competition_id: str, interactive: bool = False):
    """
    Run the full workflow for a competition.
    
    Args:
        competition_id: Kaggle competition ID
        interactive: Enable human-in-the-loop mode
    """
    print(f"\n{'='*80}")
    print(f"Kaggle Multi-Agent System")
    print(f"{'='*80}")
    print(f"Competition: {competition_id}")
    print(f"Mode: {'Interactive' if interactive else 'Autonomous'}")
    print(f"{'='*80}\n")
    
    # Test LLM connection first
    if not test_llm_connection():
        return
    
    try:
        # Run workflow
        final_state = run_workflow(competition_id)
        
        # Print summary
        print(f"\n{'='*80}")
        print(f"WORKFLOW COMPLETE")
        print(f"{'='*80}")
        
        if final_state:
            # Get the last state from the dict
            state = list(final_state.values())[0] if final_state else {}
            
            print(f"\nCompetition Analyzed: {state.get('competition_type', 'Unknown')}")
            print(f"Evaluation Metric: {state.get('evaluation_metric', 'Unknown')}")
            print(f"Best Model: {state.get('best_model', 'None')}")
            print(f"Best CV Score: {state.get('best_cv_score', 0):.4f}")
            print(f"Submission: {'Yes' if state.get('submission_ready') else 'No'}")
            
            if state.get('errors'):
                print(f"\nErrors:")
                for error in state['errors']:
                    print(f"  - {error}")
            
            if state.get('warnings'):
                print(f"\nWarnings:")
                for warning in state['warnings']:
                    print(f"  - {warning}")
        
        print(f"\n{'='*80}\n")
        
    except KeyboardInterrupt:
        print("\n\nWorkflow interrupted by user")
    except Exception as e:
        print(f"\n\nWorkflow failed: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Kaggle Multi-Agent System with LangGraph',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full workflow for a competition
  python main.py --competition playground-series-s4e12
  
  # Run with human-in-the-loop
  python main.py --competition playground-series-s4e12 --interactive
  
  # Test LLM connection
  python main.py --test-llm
  
  # Visualize workflow graph
  python main.py --visualize
        """
    )
    
    parser.add_argument(
        '--competition',
        type=str,
        help='Kaggle competition ID to participate in'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Enable human-in-the-loop mode for critical decisions'
    )
    
    parser.add_argument(
        '--test-llm',
        action='store_true',
        help='Test LLM API connection'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Visualize the workflow graph'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='graph.png',
        help='Output path for graph visualization'
    )
    
    args = parser.parse_args()
    
    # Handle different modes
    if args.test_llm:
        test_llm_connection()
    elif args.visualize:
        visualize_graph(args.output)
    elif args.competition:
        run_competition(args.competition, args.interactive)
    else:
        parser.print_help()
        print("\nPlease specify a competition ID or action")
        print("Example: python main.py --competition playground-series-s4e12")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
