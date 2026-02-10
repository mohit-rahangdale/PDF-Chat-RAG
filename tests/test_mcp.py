import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mcp_server import TOOLS, process_tool_call


def test_mcp_tools_defined():
    """Test that MCP tools are defined."""
    assert len(TOOLS) == 3
    tool_names = [t['name'] for t in TOOLS]
    assert 'retrieve_documents' in tool_names
    assert 'run_agent' in tool_names
    assert 'train_model' in tool_names


def test_retrieve_documents_error_handling():
    """Test retrieval error handling when index missing."""
    result = process_tool_call('retrieve_documents', {'query': 'test'})
    # Either error or empty results, both acceptable for missing index
    assert 'error' in result or 'results' in result
