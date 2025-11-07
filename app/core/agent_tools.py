
from app.core.tools import rag_tool_fn, summarizer_tool_fn, extractor_tool_fn

available_tools = {
    "rag_tool_fn": lambda q: rag_tool_fn(q, k=4)["answer"],
    "summarizer_tool_fn": lambda s="concise": summarizer_tool_fn(s)["summary"],
    "extractor_tool_fn": lambda e="names, dates, and amounts": extractor_tool_fn(e),
}
