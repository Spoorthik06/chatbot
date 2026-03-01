from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.contrib.auth.models import User
from django.conf import settings

from conversations.services import (
    ConversationService,
    ConversationMemoryService,
)

from aiagent.gemini import GeminiService
from aiagent.ollama_service import OllamaService
from aiagent.memory_extractor import MemoryExtractionService
from documents.models import Document
from retrieval.hybrid_retrieval import HybridRetrieval
# from aiagent.openai import OpenAIService


class ChatAPIView(APIView):
    def get(self, request):
        print("GET working (calling Ollama)")

        # Fake test data
        user_message = "hi"
        conversation_id = 2

        # Use Ollama directly
        service = OllamaService(model=settings.OLLAMA_MODEL)

        prompt = f"""You are a helpful AI assistant.
USER: {user_message}
ASSISTANT:"""

        reply = service.get_response(prompt)

        return Response({
            "conversation_id": conversation_id,
            "reply": reply
        })
    def post(self, request):
        print("post working")

        user_message = request.data.get("message")
        conversation_id = request.data.get("conversation_id")
        
        if not user_message:
            return Response(
                {"error": "Message is required"},
                status=status.HTTP_400_BAD_REQUEST
            )

        # temp user (auth later)
        user = User.objects.first()

        # 1️ Get or create conversation
        try:
            conversation = ConversationService.get_or_create_conversation(
                user=user,
                conversation_id=conversation_id
            )
        except ValueError as e:
            return Response(
                {"error": str(e)},
                status=status.HTTP_400_BAD_REQUEST
            )

        # 2️ Save user message
        ConversationService.save_message(
            conversation=conversation,
            role="user",
            content={"text": user_message}
        )

        # 3️ Fetching short-term memory (last-5 messages)
        recent_messages = ConversationService.get_recent_messages(
            conversation=conversation,
            limit=5
        )

        # 4️ fetching long-term memory (key–value → summary)
        long_term_memory = ConversationMemoryService.build_summary(conversation)

        # 4.5️⃣ RAG retrieval (DISABLED - paste HyDE context manually for demo)
        rag_context = None
        sources = []
        # To enable RAG: uncomment the block below and fix embedding provider
        # user_has_docs = Document.objects.filter(user=user, processed=True).exists()
        # if user_has_docs:
        #     try:
        #         retrieval = HybridRetrieval()
        #         retrieved_chunks = retrieval.retrieve_with_metadata(query=user_message, n_results=3)
        #         if retrieved_chunks:
        #             rag_context = "RELEVANT DOCUMENTS:\n"
        #             for i, chunk in enumerate(retrieved_chunks, 1):
        #                 rag_context += f"\n[Source {i}: {chunk.get('source_document', 'Unknown')}]\n"
        #                 rag_context += f"{chunk['text']}\n"
        #                 sources.append({'source': chunk.get('source_document', 'Unknown'), 'topic': chunk.get('metadata', {}).get('topic', 'general')})
        #     except Exception as e:
        #         print(f"RAG Error: {e}")

        # 5️⃣ Build prompt
        prompt = "You are a helpful assistant. Answer the user's question directly and concisely.\n\n"

        if long_term_memory:
            prompt += f"Context about the user: {long_term_memory}\n\n"

        if rag_context:
            prompt += f"{rag_context}\nUse the above context to answer accurately.\n\n"

        # Add last user message only (tinyllama gets confused with long history)
        prompt += f"User: {user_message}\nAssistant:"

         # 6️ calling model after saving user msg (MAIN LLM CALL with RAG context)
    
        if settings.LLM_PROVIDER == "ollama":
            service = OllamaService(model=settings.OLLAMA_MODEL)
        elif settings.LLM_PROVIDER == "gemini":
            service = GeminiService()
        else:
            service = GeminiService()  # Default
        
        reply = service.get_response(prompt)
        #we can change the service here to OpenAI if needed
        #service = OpenAIService()
        #reply = service.get_response(user_message)

        # 7️ Save assistant reply
        ConversationService.save_message(
            conversation=conversation,
            role="assistant",
            content={"text": reply}
        )

        # 8️ Memory extraction (3rd LLM call - COMMENTED FOR TESTING)
        # memory_result = MemoryExtractionService.extract(user_message)
        # 
        # if memory_result.get("s") == 1:
        #     ConversationMemoryService.upsert_memory(
        #         conversation=conversation,
        #         memories=memory_result.get("m", [])
        #     )

        # Build response
        response_data = {
            "conversation_id": conversation.id,
            "reply": reply
        }
        
        # Add RAG metadata if used
        if rag_context:
            response_data["rag_used"] = True
            response_data["sources"] = sources
        else:
            response_data["rag_used"] = False

        return Response(response_data, status=status.HTTP_200_OK)
