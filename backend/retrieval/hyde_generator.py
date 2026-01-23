from aiagent.gemini import GeminiService
from aiagent.ollama_service import OllamaService
from django.conf import settings


class HyDEGenerator:
    """
    Generate hypothetical answers for improved retrieval
    """
    
    def __init__(self):
        # Use configured LLM provider
        if settings.LLM_PROVIDER == "ollama":
            self.llm = OllamaService(model=settings.OLLAMA_MODEL)
        elif settings.LLM_PROVIDER == "gemini":
            self.llm = GeminiService()
        else:
            # Default to Gemini
            self.llm = GeminiService()
    
    def generate_hypothetical_answer(self, query):
        """
        Generate a hypothetical answer to the query
        
        Args:
            query: User's question
            
        Returns:
            str: Hypothetical answer
        """
        prompt = f"""You are a helpful AI assistant. Generate a concise, accurate answer to the following question as if you were writing a textbook explanation.

Question: {query}

Generate a brief answer (2-3 sentences) that sounds like it came from an academic document or textbook. Include relevant terminology and concepts.

Answer:"""
        
        try:
            hypothetical_answer = self.llm.get_response(prompt)
            return hypothetical_answer.strip()
        except Exception as e:
            print(f"Error generating hypothetical answer: {e}")
            # Fallback: return the query itself
            return query
