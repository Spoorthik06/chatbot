from documents.models import Document, DocumentChunk
from documents.parsers import DocumentParser
from retrieval.chunking import TextChunker
from retrieval.metadata_extractor import MetadataExtractor
from retrieval.embeddings import GeminiEmbeddings
from retrieval.vector_store import VectorStore
import uuid


class DocumentProcessor:
    """
    Process uploaded documents: parse, chunk, extract metadata, embed, and store in vector DB
    """
    
    def __init__(self):
        self.chunker = TextChunker(chunk_size=500, overlap=50)
        self.embeddings = GeminiEmbeddings()
        self.vector_store = VectorStore()
    
    def process_document(self, document_id):
        """
        Process a document: parse, chunk, embed, and store
        
        Args:
            document_id: ID of Document to process
            
        Returns:
            dict: Processing results
        """
        try:
            # Get document
            document = Document.objects.get(id=document_id)
            
            # Parse document to extract text
            file_path = document.file.path
            text = DocumentParser.parse_document(file_path, document.file_type)
            
            if not text or len(text.strip()) < 50:
                return {
                    'success': False,
                    'error': 'Document text too short or empty'
                }
            
            # Extract base metadata
            base_metadata = {
                'source_document': document.title,
                'document_id': document.id,
                'file_type': document.file_type,
            }
            
            # Chunk the text
            chunks = self.chunker.chunk_text(text, metadata=base_metadata)
            
            if not chunks:
                return {
                    'success': False,
                    'error': 'Could not create chunks from document'
                }
            
            # Delete existing chunks if reprocessing
            existing_chunks = DocumentChunk.objects.filter(document=document)
            if existing_chunks.exists():
                # Delete from vector store
                chunk_ids = [c.embedding_id for c in existing_chunks]
                self.vector_store.delete_chunks(chunk_ids)
                # Delete from database
                existing_chunks.delete()
            
            print(f"Processing {len(chunks)} chunks...")
            
            # Prepare data for embedding
            chunk_texts = [chunk_data['text'] for chunk_data in chunks]
            
            # Generate embeddings
            print("Generating embeddings...")
            embeddings = self.embeddings.embed_batch(chunk_texts)
            
            # Create chunk records and prepare for vector store
            created_chunks = []
            chunk_ids = []
            chunk_metadatas = []
            
            for i, chunk_data in enumerate(chunks):
                # Extract additional metadata
                full_metadata = MetadataExtractor.extract_metadata(
                    chunk_data['text'],
                    document
                )
                full_metadata.update(chunk_data['metadata'])
                
                # Create unique embedding ID
                embedding_id = f"doc{document.id}_chunk{i}_{uuid.uuid4().hex[:8]}"
                
                # Save chunk to database
                chunk = DocumentChunk.objects.create(
                    document=document,
                    chunk_index=i,
                    text_content=chunk_data['text'],
                    metadata=full_metadata,
                    embedding_id=embedding_id
                )
                created_chunks.append(chunk)
                chunk_ids.append(embedding_id)
                
                # Prepare metadata for vector store (must be simple types)
                vector_metadata = {
                    'document_id': document.id,
                    'source': document.title,
                    'chunk_index': i,
                    'topic': full_metadata.get('topic', 'general'),
                    'content_type': full_metadata.get('content_type', 'text'),
                    'difficulty': full_metadata.get('difficulty', 'beginner')
                }
                chunk_metadatas.append(vector_metadata)
            
            # Add to vector store
            print("Storing embeddings in vector database...")
            self.vector_store.add_chunks(
                chunk_ids=chunk_ids,
                embeddings=embeddings,
                texts=chunk_texts,
                metadatas=chunk_metadatas
            )
            
            # Update document status
            document.processed = True
            document.chunk_count = len(created_chunks)
            document.save()
            
            return {
                'success': True,
                'document_id': document.id,
                'document_title': document.title,
                'chunks_created': len(created_chunks),
                'total_text_length': len(text),
                'embeddings_generated': len(embeddings),
                'vector_store_size': self.vector_store.count_chunks()
            }
            
        except Document.DoesNotExist:
            return {
                'success': False,
                'error': f'Document {document_id} not found'
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
