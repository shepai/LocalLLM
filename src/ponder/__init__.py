"""ponder — a local research assistant that thinks things through, running on Ollama."""
from .agent import Draft, Researcher, Result, Source, ask
from .config import EFFORTS, Config, DrafterSpec
from .fetch import Fetcher, Page
from .llm import ChatResponse, LLMError, OllamaClient
from .persona import Persona, init_persona
from .search import DuckDuckGoSearch, SearchResult, SearxngSearch

__version__ = "0.3.0"

__all__ = [
    "ask", "EFFORTS", "Researcher", "Result", "Source", "Draft", "Config", "DrafterSpec",
    "OllamaClient", "ChatResponse", "LLMError", "Fetcher", "Page", "Persona", "init_persona",
    "DuckDuckGoSearch", "SearxngSearch", "SearchResult", "__version__",
]
