"""Launch a paired ReAct round robin."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.react_agent.versus_benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
