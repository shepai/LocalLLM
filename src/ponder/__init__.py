"""ponder — a local research assistant that thinks things through, running on Ollama."""
from .agent import Draft, Researcher, Result, Source, ask
from .config import EFFORTS, Config, DrafterSpec
from .fetch import Fetcher, Page
from .files import InputFile, OutputFile, load_bytes, load_inputs
from .llm import ChatResponse, LLMError, OllamaClient
from .persona import Persona, init_persona
from .search import DuckDuckGoSearch, SearchResult, SearxngSearch

__version__ = "0.10.0"

__all__ = [
    "ask", "EFFORTS", "Researcher", "Result", "Source", "Draft", "Config", "DrafterSpec",
    "InputFile", "OutputFile", "load_inputs", "load_bytes", "OllamaClient", "ChatResponse", "LLMError", "Fetcher", "Page", "Persona", "init_persona",
    "DuckDuckGoSearch", "SearxngSearch", "SearchResult", "__version__",
]
