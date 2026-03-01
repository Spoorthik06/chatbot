from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.contrib.auth.models import User

from documents.models import Document
from retrieval.hybrid_retrieval import HybridRetrieval


class RAGDebugAPIView(APIView):
    """
    Debug endpoint to test RAG retrieval without full chat flow
    """
    def get(self, request):
        # Accept question via URL param: /api/rag/debug/?q=your+question
        query = request.GET.get('q', 'What is the Fundamental Theorem of Calculus?')
        request._full_data = {"query": query}
        return self.post(request)
    def post(self, request):
        query = request.data.get("query")
        
        if not query:
            return Response(
                {"error": "Query is required"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # TEMP user
        user = User.objects.first()
        
        # Check if user has processed documents
        user_has_docs = Document.objects.filter(user=user, processed=True).exists()
        
        if not user_has_docs:
            return Response(
                {"error": "No processed documents found. Please process documents first."},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        try:
            retrieval = HybridRetrieval()
            
            # Get standard retrieval results
            print(f"\n{'='*60}")
            print(f"STANDARD RETRIEVAL")
            print(f"{'='*60}")
            standard_results = retrieval._standard_retrieve(query, n_results=3)
            
            # Get HyDE retrieval results  
            print(f"\n{'='*60}")
            print(f"HYDE RETRIEVAL")
            print(f"{'='*60}")
            hyde_results = retrieval._hyde_retrieve(query, n_results=3)
            
            # Merge and re-rank
            print(f"\n{'='*60}")
            print(f"MERGE & RE-RANK")
            print(f"{'='*60}")
            all_results = standard_results + hyde_results
            final_results = retrieval._merge_and_rerank(all_results, n_results=3)
            
            # Get HyDE hypothesis text for display
            hyde_hypothesis = retrieval.last_hypothesis if hasattr(retrieval, 'last_hypothesis') else "See HyDE chunks above"

            # Format response
            response_data = {
                "original_query": query,
                "hyde_hypothesis": hyde_hypothesis,

                "standard_retrieval": {
                    "input": query,
                    "method": "Embed query directly → Search",
                    "results_count": len(standard_results),
                    "chunks": [
                        {
                            "chunk_id": r['chunk_id'],
                            "text_preview": r['text'][:200] + "..." if len(r['text']) > 200 else r['text'],
                            "source": r['metadata'].get('source', 'Unknown'),
                            "topic": r['metadata'].get('topic', 'unknown'),
                            "distance": r['distance']
                        }
                        for r in standard_results
                    ]
                },

                "hyde_retrieval": {
                    "input": hyde_hypothesis,
                    "method": "Generate hypothesis → Embed → Search",
                    "results_count": len(hyde_results),
                    "chunks": [
                        {
                            "chunk_id": r['chunk_id'],
                            "text_preview": r['text'][:200] + "..." if len(r['text']) > 200 else r['text'],
                            "source": r['metadata'].get('source', 'Unknown'),
                            "topic": r['metadata'].get('topic', 'unknown'),
                            "distance": r['distance']
                        }
                        for r in hyde_results
                    ]
                },

                "final_merged": {
                    "method": "Merge both + De-duplicate + Re-rank",
                    "results_count": len(final_results),
                    "chunks": [
                        {
                            "chunk_id": r['chunk_id'],
                            "text_preview": r['text'][:200] + "..." if len(r['text']) > 200 else r['text'],
                            "source": r['metadata'].get('source', 'Unknown'),
                            "topic": r['metadata'].get('topic', 'unknown'),
                            "distance": r['distance'],
                            "found_by": r['source']
                        }
                        for r in final_results
                    ]
                }
            }
            
            print(f"\n{'='*60}")
            print(f"FINAL RESPONSE")
            print(f"{'='*60}")
            print(f"Original Query: {query}")
            print(f"Standard Results: {len(standard_results)}")
            print(f"HyDE Results: {len(hyde_results)}")
            print(f"Final Merged: {len(final_results)}")
            print(f"{'='*60}\n")
            
            return Response(response_data, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response(
                {"error": str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
