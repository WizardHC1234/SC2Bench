"""Run the compacting ReAct benchmark; all code and tokenizer assets stay outside records."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.react_agent.benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
