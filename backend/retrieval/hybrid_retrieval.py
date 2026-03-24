"""
Hybrid Retrieval: Standard → HyDE → Merge/Rerank
--------------------------------------------------
Matches the flow documented in gsm8k_rag_response.json:

  query
   ├─ Standard: embed(query) → ChromaDB → chunks_A
   └─ HyDE:     generate_hypothesis → embed → ChromaDB → chunks_B

  Merge:  deduplicate by chunk_id, keep best (lowest) distance
  Boost:  chunks found by BOTH paths → distance × 0.85 (marked "both")
  Return: top N sorted by distance, enriched with Postgres metadata
"""

from __future__ import annotations
from retrieval.embeddings import EmbeddingsService
from retrieval.vector_store import VectorStore
from retrieval.hyde_generator import HyDEGenerator
from retrieval.math_detector import MathQueryDetector
from documents.models import DocumentChunk


class HybridRetrieval:

    def __init__(self):
        self.embeddings = EmbeddingsService()
        self.vector_store = VectorStore()
        self.hyde_gen = HyDEGenerator()

    # ── Public API ────────────────────────────────────────────

    def retrieve(self, query: str, n_results: int = 4, use_hyde: bool = True) -> list[dict]:
        """Run Standard + HyDE retrieval, merge, rerank, return top N chunks."""
        chunks, _ = self._retrieve_with_trace_internal(query, n_results, use_hyde)
        return chunks

    def retrieve_with_trace(
        self, query: str, n_results: int = 4, use_hyde: bool = True, prompt: str = ""
    ) -> tuple[list[dict], dict]:
        """
        Full pipeline that also returns a trace dict matching gsm8k_rag_response.json:

        {
          "query": "...",
          "standard_retrieval": { "input", "method", "results_count", "chunks": [...] },
          "hyde_retrieval":     { "input", "method", "results_count", "chunks": [...] },
          "final_merged":       { "method", "results_count", "chunks": [...] },
          "prompt_sent_to_llm": "..."
        }

        Returns: (enriched_chunks, trace_dict)
        """
        chunks, trace = self._retrieve_with_trace_internal(query, n_results, use_hyde)
        enriched = self._enrich(chunks)
        trace["prompt_sent_to_llm"] = prompt   # filled in by views.py after building prompt
        trace["final_merged"]["chunks"] = [
            {
                "chunk_id":    c["chunk_id"],
                "text_preview": (c.get("text", "") or "")[:200],
                "source":       c.get("source_document", "Unknown"),   # from Postgres
                "distance":     c.get("distance", 0),
                "found_by":     c.get("found_by", ""),
            }
            for c in enriched
        ]
        return enriched, trace

    def retrieve_with_metadata(self, query: str, n_results: int = 4, use_hyde: bool = True) -> list[dict]:
        """Same as retrieve() but enriches each chunk with Postgres DB metadata."""
        chunks, _ = self._retrieve_with_trace_internal(query, n_results, use_hyde)
        return self._enrich(chunks)

    # ── Internal core ─────────────────────────────────────────

    def _retrieve_with_trace_internal(
        self, query: str, n_results: int, use_hyde: bool
    ) -> tuple[list[dict], dict]:
        """
        Core pipeline. Returns (merged_chunks, partial_trace).
        trace is missing prompt_sent_to_llm and final_merged.chunks (added by caller).
        """
        qmeta = MathQueryDetector.get_query_metadata(query)
        topic = qmeta["topic"]
        qtype = qmeta["query_type"]
        print(f"[Retrieval] math={qmeta['is_math']} word_problem={qmeta['is_word_problem']} topic={topic} type={qtype}")

        # Step 1 - Standard retrieval
        print("[Retrieval] Step 1: Standard retrieval...")
        standard_chunks = self._standard_retrieve(query, n_results)
        print(f"[Retrieval]   -> {len(standard_chunks)} chunks")

        # Step 2 - HyDE retrieval
        hypothesis = query  # fallback if hyde disabled
        hyde_chunks: list[dict] = []
        if use_hyde:
            print("[Retrieval] Step 2: Generating HyDE hypothesis...")
            hypothesis = self.hyde_gen.generate_hypothetical_answer(query, topic, qtype)
            print(f"[Retrieval]   Hypothesis: {hypothesis[:80]}...")
            hyde_chunks = self._hyde_retrieve(hypothesis, n_results)
            print(f"[Retrieval]   -> {len(hyde_chunks)} chunks")

        # Step 3 - Merge + Rerank
        all_chunks = standard_chunks + hyde_chunks
        print(f"[Retrieval] Step 3: Merge/rerank {len(all_chunks)} candidates...")
        final = self._merge_and_rerank(all_chunks, n_results)
        print(f"[Retrieval]   -> {len(final)} final chunks returned")

        # Build partial trace (matches gsm8k_rag_response.json shape)
        trace = {
            "query": query,
            "standard_retrieval": {
                "input":        query,
                "method":       "Embed query directly → Search",
                "results_count": len(standard_chunks),
                "chunks": [
                    {
                        "chunk_id":    c["chunk_id"],
                        "text_preview": (c.get("text", "") or "")[:200],
                        "source":       c.get("metadata", {}).get("source", "Unknown"),
                        "distance":     round(c["distance"], 2),
                    }
                    for c in standard_chunks
                ],
            },
            "hyde_retrieval": {
                "input":        hypothesis,
                "method":       "Generate hypothesis → Embed → Search",
                "results_count": len(hyde_chunks),
                "chunks": [
                    {
                        "chunk_id":    c["chunk_id"],
                        "text_preview": (c.get("text", "") or "")[:200],
                        "source":       c.get("metadata", {}).get("source", "Unknown"),
                        "distance":     round(c["distance"], 2),
                    }
                    for c in hyde_chunks
                ],
            },
            "final_merged": {
                "method":        "Merge + De-duplicate + Re-rank (×0.85 for multi-hit)",
                "results_count": len(final),
                "chunks":        [],   # filled by retrieve_with_trace()
            },
            "prompt_sent_to_llm": "",   # filled by views.py
        }

        return final, trace

    # ── Internal helpers ──────────────────────────────────────

    def _enrich(self, chunks: list[dict]) -> list[dict]:
        """Enriches raw retrieval chunks with full text from Postgres DocumentChunk."""
        enriched = []
        for chunk in chunks:
            try:
                db_chunk = DocumentChunk.objects.get(embedding_id=chunk["chunk_id"])
                enriched.append({
                    "text":             db_chunk.text_content,
                    "metadata":         db_chunk.metadata,
                    "source_document":  db_chunk.document.title,
                    "distance":         round(chunk["distance"], 2),
                    "retrieval_method": chunk["found_by"],
                    "boosted":          chunk["found_by"] == "both",
                    "chunk_id":         chunk["chunk_id"],
                    "found_by":         chunk["found_by"],
                })
            except DocumentChunk.DoesNotExist:
                enriched.append({
                    "text":             chunk.get("text", ""),
                    "metadata":         chunk.get("metadata", {}),
                    "source_document":  "Unknown",
                    "distance":         round(chunk["distance"], 2),
                    "retrieval_method": chunk["found_by"],
                    "boosted":          chunk["found_by"] == "both",
                    "chunk_id":         chunk["chunk_id"],
                    "found_by":         chunk["found_by"],
                })
        return enriched


    # ── Internal helpers ──────────────────────────────────────

    def _standard_retrieve(self, query: str, n: int) -> list[dict]:
        try:
            emb = self.embeddings.embed_query(query)
            results = self.vector_store.search(emb, n_results=n)
            return self._parse_results(results, source="standard")
        except Exception as e:
            print(f"[Retrieval] Standard error: {e}")
            return []

    def _hyde_retrieve(self, hypothesis: str, n: int) -> list[dict]:
        try:
            emb = self.embeddings.embed_text(hypothesis)
            results = self.vector_store.search(emb, n_results=n)
            return self._parse_results(results, source="hyde")
        except Exception as e:
            print(f"[Retrieval] HyDE error: {e}")
            return []

    @staticmethod
    def _parse_results(results: dict | None, source: str) -> list[dict]:
        if not results:
            return []
        ids       = results.get("ids", [[]])[0]
        docs      = results.get("documents", [[]])[0]
        metas     = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        chunks = []
        for i, cid in enumerate(ids):
            chunks.append({
                "chunk_id": cid,
                "text":     docs[i]      if i < len(docs)      else "",
                "metadata": metas[i]     if i < len(metas)     else {},
                "distance": distances[i] if i < len(distances) else 1.0,
                "found_by": source,
            })
        return chunks

    @staticmethod
    def _merge_and_rerank(all_chunks: list[dict], n: int) -> list[dict]:
        """
        Deduplicate by chunk_id. Chunks found by both paths get
        distance × 0.85 and found_by = "both".
        """
        best: dict[str, dict] = {}
        hit_count: dict[str, int] = {}

        for chunk in all_chunks:
            cid = chunk["chunk_id"]
            hit_count[cid] = hit_count.get(cid, 0) + 1

            if cid not in best:
                best[cid] = chunk.copy()
            else:
                if chunk["distance"] < best[cid]["distance"]:
                    best[cid] = chunk.copy()

        # Apply multi-hit boost and label
        for cid, chunk in best.items():
            if hit_count[cid] >= 2:
                chunk["distance"] *= 0.85
                chunk["found_by"] = "both"

        return sorted(best.values(), key=lambda c: c["distance"])[:n]
