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

        # TEMP user (auth later)
        user = User.objects.first()

        # 1️⃣ Get or create conversation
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

        # 2️⃣ Save user message
        ConversationService.save_message(
            conversation=conversation,
            role="user",
            content={"text": user_message}
        )

        # 3️⃣ Fetch short-term memory (last 5 messages)
        recent_messages = ConversationService.get_recent_messages(
            conversation=conversation,
            limit=5
        )

        # 4️⃣ Fetch long-term memory (key–value → summary)
        long_term_memory = ConversationMemoryService.build_summary(conversation)

        # 4.5️⃣ NEW: Fetch RAG context (if documents available)
        rag_context = None
        sources = []
        
        # Check if user has processed documents
        user_has_docs = Document.objects.filter(user=user, processed=True).exists()
        
        if user_has_docs:
            try:
                print(f"📚 RAG: Retrieving context for query: {user_message[:50]}...")
                retrieval = HybridRetrieval()
                retrieved_chunks = retrieval.retrieve_with_metadata(
                    query=user_message,
                    n_results=3,
                    use_hyde=True
                )
                
                if retrieved_chunks:
                    # Format RAG context
                    rag_context = "RELEVANT DOCUMENTS:\n"
                    for i, chunk in enumerate(retrieved_chunks, 1):
                        rag_context += f"\n[Source {i}: {chunk.get('source_document', 'Unknown')}]\n"
                        rag_context += f"{chunk['text']}\n"
                        
                        # Track sources for citation
                        sources.append({
                            'source': chunk.get('source_document', 'Unknown'),
                            'topic': chunk.get('metadata', {}).get('topic', 'general')
                        })
                    
                    print(f"✅ RAG: Retrieved {len(retrieved_chunks)} relevant chunks")
                else:
                    print("⚠️  RAG: No relevant chunks found")
            except Exception as e:
                print(f"❌ RAG Error: {e}")
                # Continue without RAG if error occurs

        # 5️⃣ Build final prompt (NOW with 3 contexts: long-term + RAG + short-term)
        prompt = "You are a helpful AI assistant.\n\n"

        if long_term_memory:
            prompt += f"LONG-TERM CONTEXT:\n{long_term_memory}\n\n"

        # ADD RAG CONTEXT HERE
        if rag_context:
            prompt += f"{rag_context}\n"
            prompt += "Use the above documents to answer accurately. Cite sources when relevant.\n\n"

        prompt += "RECENT CONVERSATION:\n"
        for msg in recent_messages:
            prompt += f"{msg.role.upper()}: {msg.content.get('text', '')}\n"

        prompt += "ASSISTANT:"

         # 6️⃣ calling model after saving user msg (MAIN LLM CALL with RAG context)
        # Use configured LLM provider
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

        # 7️⃣ Save assistant reply
        ConversationService.save_message(
            conversation=conversation,
            role="assistant",
            content={"text": reply}
        )

        # 8️⃣ Memory extraction (3rd LLM call - COMMENTED FOR TESTING)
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
