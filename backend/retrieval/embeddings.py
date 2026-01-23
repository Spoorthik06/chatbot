import google.generativeai as genai
from django.conf import settings
import time
from aiagent.ollama_service import OllamaService


class EmbeddingsService:
    """
    Unified embeddings service - supports multiple providers
    """
    
    def __init__(self):
        self.provider = settings.EMBEDDING_PROVIDER
        
        if self.provider == "ollama":
            self.ollama = OllamaService(model=settings.OLLAMA_MODEL)
        elif self.provider == "gemini":
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self.gemini_model = 'models/embedding-001'
    
    def embed_text(self, text):
        """Generate embedding for text"""
        if self.provider == "ollama":
            return self.ollama.generate_embeddings(text)
        elif self.provider == "gemini":
            result = genai.embed_content(
                model=self.gemini_model,
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
    
    def embed_query(self, query):
        """Generate embedding for search query"""
        if self.provider == "ollama":
            return self.ollama.generate_embeddings(query)
        elif self.provider == "gemini":
            result = genai.embed_content(
                model=self.gemini_model,
                content=query,
                task_type="retrieval_query"
            )
            return result['embedding']
    
    def embed_batch(self, texts, batch_size=100):
        """Generate embeddings for multiple texts"""
        embeddings = []
        
        for i, text in enumerate(texts):
            embedding = self.embed_text(text)
            embeddings.append(embedding)
            
            # Progress indicator
            if (i + 1) % 10 == 0:
                print(f"  Embedded {i + 1}/{len(texts)} chunks...")
            
            # Small delay for Gemini to avoid rate limits
            if self.provider == "gemini":
                time.sleep(0.1)
        
        return embeddings


# Backward compatibility
class GeminiEmbeddings(EmbeddingsService):
    """Legacy class name for compatibility"""
    pass
