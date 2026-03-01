from retrieval.embeddings import GeminiEmbeddings
from retrieval.vector_store import VectorStore
from retrieval.hyde_generator import HyDEGenerator
from documents.models import DocumentChunk


class HybridRetrieval:
    """
    Hybrid retrieval combining HyDE and standard query embeddings
    """
    
    def __init__(self):
        self.embeddings = GeminiEmbeddings()
        self.vector_store = VectorStore()
        self.hyde_generator = HyDEGenerator()
    
    def retrieve(self, query, n_results=5, use_hyde=True):
        """
        Retrieve relevant chunks using hybrid approach
        
        Args:
            query: User's question
            n_results: Number of results to return
            use_hyde: Whether to use HyDE (set False for standard retrieval only)
            
        Returns:
            list: List of retrieved chunks with metadata
        """
        all_results = []
        
        # 1. Standard query retrieval
        print(f"🔍 Standard retrieval for: {query[:50]}...")
        standard_results = self._standard_retrieve(query, n_results)
        all_results.extend(standard_results)
        
        # 2. HyDE retrieval (optional)
        if use_hyde:
            print(f"🎯 HyDE retrieval...")
            hyde_results = self._hyde_retrieve(query, n_results)
            all_results.extend(hyde_results)
        
        # 3. Merge and re-rank
        print(f"🔄 Merging and re-ranking {len(all_results)} results...")
        final_results = self._merge_and_rerank(all_results, n_results)
        
        return final_results
    
    def _standard_retrieve(self, query, n_results):
        """
        Standard retrieval: query → embedding → search
        """
        try:
            # Embed query
            query_embedding = self.embeddings.embed_query(query)
            
            # Search vector store
            results = self.vector_store.search(query_embedding, n_results=n_results)
            
            # Format results
            chunks = []
            if results and results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    chunks.append({
                        'chunk_id': results['ids'][0][i],
                        'text': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i],
                        'source': 'standard'
                    })
            
            return chunks
        except Exception as e:
            print(f"Error in standard retrieval: {e}")
            return []
    
    def _hyde_retrieve(self, query, n_results):
        """
        HyDE retrieval: query → hypothetical answer → embedding → search
        """
        try:
            # Generate hypothetical answer
            hypothetical_answer = self.hyde_generator.generate_hypothetical_answer(query)
            self.last_hypothesis = hypothetical_answer  # ← store for display
            print(f"   Generated hypothesis: {hypothetical_answer[:100]}...")
            
            # Embed hypothetical answer
            hyde_embedding = self.embeddings.embed_text(hypothetical_answer)
            
            # Search vector store
            results = self.vector_store.search(hyde_embedding, n_results=n_results)
            
            # Format results
            chunks = []
            if results and results['ids'] and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    chunks.append({
                        'chunk_id': results['ids'][0][i],
                        'text': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i],
                        'source': 'hyde'
                    })
            
            return chunks
        except Exception as e:
            print(f"Error in HyDE retrieval: {e}")
            return []
    
    def _merge_and_rerank(self, all_chunks, n_results):
        """
        Merge results from both methods and re-rank by relevance
        """
        # Remove duplicates (keep the one with lower distance)
        unique_chunks = {}
        for chunk in all_chunks:
            chunk_id = chunk['chunk_id']
            if chunk_id not in unique_chunks:
                unique_chunks[chunk_id] = chunk
            else:
                # Keep the one with lower distance (more similar)
                if chunk['distance'] < unique_chunks[chunk_id]['distance']:
                    unique_chunks[chunk_id] = chunk
                    # Boost score if found by both methods
                    chunk['boosted'] = True
        
        # Convert to list and sort by distance (lower = more relevant)
        merged = list(unique_chunks.values())
        
        # Boost chunks found by both methods
        for chunk in merged:
            if chunk.get('boosted'):
                chunk['distance'] *= 0.9  # 10% boost
        
        # Sort by distance
        merged.sort(key=lambda x: x['distance'])
        
        # Return top n_results
        return merged[:n_results]
    
    def retrieve_with_metadata(self, query, n_results=5, use_hyde=True):
        """
        Retrieve chunks and enrich with full database metadata
        
        Returns:
            list: Chunks with full metadata from database
        """
        chunks = self.retrieve(query, n_results, use_hyde)
        
        enriched_chunks = []
        for chunk in chunks:
            # Get full chunk from database
            try:
                db_chunk = DocumentChunk.objects.get(embedding_id=chunk['chunk_id'])
                enriched_chunks.append({
                    'text': db_chunk.text_content,
                    'metadata': db_chunk.metadata,
                    'source_document': db_chunk.document.title,
                    'distance': chunk['distance'],
                    'retrieval_method': chunk['source']
                })
            except DocumentChunk.DoesNotExist:
                # Fallback to vector store data
                enriched_chunks.append(chunk)
        
        return enriched_chunks
