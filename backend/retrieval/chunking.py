import re


class TextChunker:
    """
    Smart chunking for mathematical documents
    Preserves semantic units like theorems, definitions, proofs
    """
    
    def __init__(self, chunk_size=500, overlap=100):
        """
        Args:
            chunk_size: Target size in tokens (roughly words)
            overlap: Number of tokens to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text, metadata=None):
        """
        Split text into semantic chunks
        
        Args:
            text: Full document text
            metadata: Optional metadata dict
            
        Returns:
            List of dicts with 'text' and 'metadata'
        """
        if not text or not text.strip():
            return []
        
        # First, try to split by semantic markers
        semantic_chunks = self._split_by_semantics(text)
        
        # Then, ensure chunks are within size limits
        final_chunks = []
        for chunk in semantic_chunks:
            if self._estimate_tokens(chunk) > self.chunk_size:
                # Split large chunks further
                sub_chunks = self._split_by_paragraphs(chunk)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)
        
        # Add overlap between chunks
        overlapped_chunks = self._add_overlap(final_chunks)
        
        # Format with metadata
        result = []
        for i, chunk_text in enumerate(overlapped_chunks):
            chunk_metadata = metadata.copy() if metadata else {}
            chunk_metadata['chunk_index'] = i
            chunk_metadata['chunk_type'] = self._detect_chunk_type(chunk_text)
            
            result.append({
                'text': chunk_text,
                'metadata': chunk_metadata
            })
        
        return result
    
    def _split_by_semantics(self, text):
        """
        Split by mathematical semantic markers
        """
        # Common patterns in math documents
        patterns = [
            r'\n\s*(?:Theorem|THEOREM|Definition|DEFINITION|Lemma|LEMMA|Proof|PROOF|Example|EXAMPLE|Corollary|COROLLARY)',
            r'\n\s*\d+\.\d+',  # Section numbers like 2.1
            r'\n\s*Chapter \d+',
            r'\n\s*Section \d+',
        ]
        
        # Try to split by these patterns
        for pattern in patterns:
            parts = re.split(pattern, text)
            if len(parts) > 1:
                # Rejoin with the separator
                chunks = []
                splits = re.finditer(pattern, text)
                start = 0
                for match in splits:
                    if start < match.start():
                        chunks.append(text[start:match.start()])
                    start = match.start()
                if start < len(text):
                    chunks.append(text[start:])
                return [c.strip() for c in chunks if c.strip()]
        
        # If no semantic splits found, fall back to paragraph splitting
        return self._split_by_paragraphs(text)
    
    def _split_by_paragraphs(self, text):
        """
        Split by paragraphs (double newlines)
        """
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Check if adding this paragraph exceeds chunk size
            if self._estimate_tokens(current_chunk + " " + para) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = para
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
        
        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks if chunks else [text]
    
    def _add_overlap(self, chunks):
        """
        Add overlap between consecutive chunks for context
        """
        if len(chunks) <= 1:
            return chunks
        
        overlapped = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
            else:
                # Get last few words from previous chunk
                prev_words = chunks[i-1].split()[-self.overlap:]
                overlap_text = " ".join(prev_words)
                overlapped.append(overlap_text + " " + chunk)
        
        return overlapped
    
    def _estimate_tokens(self, text):
        """
        Rough token estimation (words + formulas)
        """
        if not text:
            return 0
        # Simple word count as proxy for tokens
        return len(text.split())
    
    def _detect_chunk_type(self, text):
        """
        Detect type of mathematical content
        """
        text_lower = text.lower()
        
        if any(word in text_lower for word in ['theorem', 'lemma', 'corollary']):
            return 'theorem'
        elif 'definition' in text_lower:
            return 'definition'
        elif 'proof' in text_lower:
            return 'proof'
        elif 'example' in text_lower:
            return 'example'
        else:
            return 'text'
