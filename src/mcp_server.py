"""
Simple MCP (Model Context Protocol) server for the ML project.
Exposes RAG retrieval and agent tools.
"""

import json
import sys
from typing import Any

# MCP Tool definitions
TOOLS = [
    {
        "name": "retrieve_documents",
        "description": "Retrieve relevant documents from the knowledge base based on a query",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                },
                "k": {
                    "type": "integer",
                    "description": "Number of top documents to return (default 3)",
                    "default": 3
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "run_agent",
        "description": "Run the autonomous agent to solve a task using retrieval and reasoning",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task for the agent to perform"
                }
            },
            "required": ["task"]
        }
    },
    {
        "name": "train_model",
        "description": "Trigger a model training experiment with a given config",
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_name": {
                    "type": "string",
                    "description": "Name of the config in configs/ directory (e.g., 'baseline')",
                    "default": "baseline"
                }
            }
        }
    }
]


def retrieve_documents(query: str, k: int = 3) -> dict:
    """Retrieve documents via FAISS."""
    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
        import os
        
        index_path = 'models/faiss.index'
        if not os.path.exists(index_path):
            return {'error': 'Index not found. Please build it first with src/embed.py'}
        
        index = faiss.read_index(index_path)
        model = SentenceTransformer('all-MiniLM-L6-v2')
        q_emb = model.encode([query])
        D, I = index.search(np.array(q_emb).astype('float32'), k)
        
        # Load mapping
        mapping = []
        with open(index_path + '.meta', 'r') as f:
            for line in f:
                mapping.append(line.strip().split('\t', 1)[1])
        
        # Load docs
        docs_dir = 'data/docs'
        results = []
        for idx in I[0]:
            docname = mapping[idx]
            doc_path = os.path.join(docs_dir, docname)
            if os.path.exists(doc_path):
                with open(doc_path, 'r') as f:
                    results.append({'doc': docname, 'text': f.read()[:500]})
        
        return {'query': query, 'results': results}
    except Exception as e:
        return {'error': str(e)}


def run_agent(task: str) -> dict:
    """Run the agent."""
    try:
        from src.agent import SimpleAgent
        
        # Define a simple retriever
        def retriever(query: str, k: int = 3):
            result = retrieve_documents(query, k)
            return result.get('results', [])
        
        agent = SimpleAgent(retriever)
        output = agent.run(task)
        return output
    except Exception as e:
        return {'error': str(e)}


def train_model(config_name: str = "baseline") -> dict:
    """Trigger training."""
    try:
        from src.run_experiment import ExperimentRunner
        from src.config import load_config
        
        config_path = f'configs/{config_name}.yaml'
        cfg = load_config(config_path)
        runner = ExperimentRunner(cfg)
        success = runner.run()
        return {'status': 'success' if success else 'failed', 'experiment': config_name}
    except Exception as e:
        return {'error': str(e)}


def process_tool_call(tool_name: str, tool_input: dict) -> dict:
    """Process incoming tool calls."""
    if tool_name == "retrieve_documents":
        return retrieve_documents(**tool_input)
    elif tool_name == "run_agent":
        return run_agent(**tool_input)
    elif tool_name == "train_model":
        return train_model(**tool_input)
    else:
        return {'error': f'Unknown tool: {tool_name}'}


def main():
    """MCP server loop (simplified for stdio-based communication)."""
    print(json.dumps({"type": "tools", "tools": TOOLS}))
    
    # Read tool calls from stdin
    for line in sys.stdin:
        try:
            req = json.loads(line)
            tool_name = req.get('tool')
            tool_input = req.get('input', {})
            result = process_tool_call(tool_name, tool_input)
            print(json.dumps({"type": "result", "result": result}))
        except Exception as e:
            print(json.dumps({"type": "error", "error": str(e)}))


if __name__ == '__main__':
    main()
