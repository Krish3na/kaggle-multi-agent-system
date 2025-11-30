# Kaggle Multi-Agent System - Setup Guide

## Prerequisites

1. Python 3.8 or higher
2. Kaggle account
3. OpenAI or Anthropic API key

## Installation Steps

### 1. Clone Repository

```bash
git clone <repository-url>
cd Kaggle-SlayingMulti-AgentTeam
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Activate virtual environment:
# Windows:
venv\Scripts\activate
# Unix/MacOS:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Kaggle API

Download your Kaggle API credentials:
1. Go to https://www.kaggle.com/account
2. Scroll to "API" section
3. Click "Create New Token"
4. Save `kaggle.json` to:
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
   - Unix/MacOS: `~/.kaggle/kaggle.json`

Set permissions (Unix/MacOS only):
```bash
chmod 600 ~/.kaggle/kaggle.json
```

### 5. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:
```
OPENAI_API_KEY=your_key_here
# OR
ANTHROPIC_API_KEY=your_key_here

LLM_PROVIDER=openai
LLM_MODEL=gpt-4-turbo
```

### 6. Verify Setup

Test Kaggle API:
```bash
kaggle competitions list
```

Test LLM connection:
```bash
python main.py --test-llm
```

## Running the System

### Basic Usage

```bash
python main.py --competition playground-series-s4e12
```

### Interactive Mode

```bash
python main.py --competition playground-series-s4e12 --interactive
```

### Visualize Workflow

```bash
python main.py --visualize
```

## Configuration

Edit `configs/competitions.yaml` to:
- Add specific competitions to track
- Adjust model selection preferences
- Configure submission limits
- Set monitoring thresholds

## Troubleshooting

### Kaggle API Issues
- Verify `kaggle.json` is in correct location
- Check file permissions (Unix/MacOS)
- Test with: `kaggle competitions list`

### LLM API Issues
- Verify API key in `.env` file
- Check API key is valid and has credits
- Test with: `python main.py --test-llm`

### Import Errors
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

## Project Structure

```
agents/          - LLM-powered decision-making agents
tools/           - LangChain tools for execution
graph/           - LangGraph workflow orchestration
utils/           - Utility functions
configs/         - Configuration files
main.py          - Entry point
```

## Next Steps

1. Choose a competition (Playground Series recommended for testing)
2. Run the system: `python main.py --competition <competition-id>`
3. Monitor output and check `data/`, `models/`, and `logs/` directories
4. Review submission on Kaggle website
5. Iterate and improve based on results
