from typing import List

class SimpleAgent:
    """A minimal agent that orchestrates retrieval + action.
    This is intentionally small: it retrieves documents and returns a plan.
    Extend with tool integrations, LLM calls, or environment actions.
    """
    def __init__(self, retriever_func):
        self.retriever = retriever_func

    def run(self, query: str) -> dict:
        # retrieve supportive documents
        docs = self.retriever(query, k=3)
        plan = [
            {'step': 'retrieve', 'status': 'done'},
            {'step': 'synthesize', 'status': 'done'}
        ]
        # simple synthesis: return concatenated docs
        answer = "\n\n".join([d['text'] for d in docs])
        return {'query': query, 'answer': answer, 'plan': plan, 'sources': [d['doc'] for d in docs]}


# Example retriever function signature expected by SimpleAgent:
# def retriever(query: str, k: int) -> List[dict]:
#     return [{'doc': 'fname.txt', 'text': '...'}, ...]
