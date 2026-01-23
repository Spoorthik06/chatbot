import ollama


class OllamaService:
    """
    Ollama service for local LLM (Mistral 7B)
    """
    
    def __init__(self, model="mistral"):
        """
        Args:
            model: Ollama model name (default: mistral)
        """
        self.model = model
    
    def get_response(self, prompt):
        """
        Get response from Ollama
        
        Args:
            prompt: Input prompt
            
        Returns:
            str: Model response
        """
        try:
            response = ollama.chat(
                model=self.model,
                messages=[
                    {
                        'role': 'user',
                        'content': prompt
                    }
                ]
            )
            return response['message']['content']
        except Exception as e:
            print(f"Ollama error: {e}")
            raise Exception(f"Ollama service error: {str(e)}")
    
    def generate_embeddings(self, text):
        """
        Generate embeddings using Ollama
        
        Args:
            text: Text to embed
            
        Returns:
            list: Embedding vector
        """
        try:
            response = ollama.embeddings(
                model=self.model,
                prompt=text
            )
            return response['embedding']
        except Exception as e:
            print(f"Ollama embedding error: {e}")
            raise Exception(f"Ollama embedding error: {str(e)}")
