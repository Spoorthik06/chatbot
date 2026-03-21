"""
HyDE Generator — math-aware hypothetical document embeddings.
Selects the right prompt template based on query type so the
hypothetical answer closely matches the vocabulary of academic documents.
"""

from aiagent.ollama_service import OllamaService
from django.conf import settings

try:
    from aiagent.gemini import GeminiService
    _GEMINI_AVAILABLE = True
except Exception:
    _GEMINI_AVAILABLE = False


_WORD_PROBLEM_PROMPT = """\
You are a mathematics tutor. Write a concise worked solution to the problem below.
Show each step on its own line. State the final numeric answer clearly.

Problem: {query}

Worked solution:"""

_PROOF_PROMPT = """\
You are a mathematics professor writing lecture notes.
Write a concise, rigorous proof outline for the question below.
Use formal proof language: Let, Suppose, It follows that, Therefore, QED.

Question: {query}

Proof outline:"""

_COMPUTATION_PROMPT = """\
You are a mathematics tutor writing a worked example.
Show the method name first, then each calculation step on its own line. State the final answer.

Question: {query}

Worked example:"""

_CONCEPT_PROMPT = """\
You are writing a mathematics encyclopedia entry.
Give a precise definition and list the key properties.
Use standard mathematical notation.

Question: {query}

Encyclopedia entry:"""

_MATH_PROMPT = """\
You are a mathematics textbook author. Write a concise, accurate textbook passage
that directly answers the question. Use formal mathematical language and notation.

Topic: {topic}
Question: {query}

Textbook passage:"""

_GENERAL_PROMPT = """\
You are a knowledgeable assistant. Write a concise, accurate reference answer
to the question below in academic language.

Question: {query}

Reference answer:"""


class HyDEGenerator:
    """Generates hypothetical answers for HyDE retrieval."""

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            if settings.LLM_PROVIDER == "gemini" and _GEMINI_AVAILABLE:
                try:
                    self._llm = GeminiService()
                except Exception:
                    self._llm = OllamaService(model=settings.OLLAMA_MODEL)
            else:
                self._llm = OllamaService(model=settings.OLLAMA_MODEL)
        return self._llm

    def generate_hypothetical_answer(
        self, query: str, topic: str = "general", query_type: str = "general"
    ) -> str:
        prompt = self._pick_prompt(query, topic, query_type)
        try:
            answer = self.llm.get_response(prompt).strip()
            return answer if answer else query
        except Exception as e:
            print(f"[HyDE] Error: {e}")
            return query

    def _pick_prompt(self, query: str, topic: str, query_type: str) -> str:
        if query_type == "word_problem":
            return _WORD_PROBLEM_PROMPT.format(query=query)
        elif query_type == "proof":
            return _PROOF_PROMPT.format(query=query)
        elif query_type == "computation":
            return _COMPUTATION_PROMPT.format(query=query)
        elif query_type == "concept":
            return _CONCEPT_PROMPT.format(query=query)
        elif topic != "general":
            return _MATH_PROMPT.format(query=query, topic=topic)
        else:
            return _GENERAL_PROMPT.format(query=query)
