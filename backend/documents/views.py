from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser
from django.contrib.auth.models import User
from django.shortcuts import get_object_or_404
import os

from .models import Document, DocumentChunk
from .serializers import DocumentSerializer
from .parsers import DocumentParser
from retrieval.vector_store import VectorStore


class DocumentUploadAPIView(APIView):
    """
    Upload a new document (PDF or TXT)
    """
    parser_classes = [MultiPartParser, FormParser]
    
    def post(self, request):
        # TEMP: using first user (auth later)
        user = User.objects.first()
        
        # Get uploaded file
        file = request.FILES.get('file')
        if not file:
            return Response(
                {"error": "No file provided"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Determine file type
        file_extension = os.path.splitext(file.name)[1].lower()
        if file_extension == '.pdf':
            file_type = 'pdf'
        elif file_extension in ['.txt', '.md']:
            file_type = 'txt'
        else:
            return Response(
                {"error": "Unsupported file type. Only PDF, TXT, and Markdown files are allowed."},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Validate file size (max 10MB)
        max_size = 10 * 1024 * 1024  # 10MB
        if file.size > max_size:
            return Response(
                {"error": "File size exceeds 10MB limit"},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        # Get title from request or use filename
        title = request.data.get('title', os.path.splitext(file.name)[0])
        
        # Create document record
        document = Document.objects.create(
            user=user,
            title=title,
            file=file,
            file_type=file_type,
            file_size=file.size,
            processed=False
        )
        
        serializer = DocumentSerializer(document, context={'request': request})
        return Response(
            {
                "message": "Document uploaded successfully",
                "document": serializer.data
            },
            status=status.HTTP_201_CREATED
        )


class DocumentListAPIView(APIView):
    """
    List all documents for the user
    """
    
    def get(self, request):
        # TEMP: using first user (auth later)
        user = User.objects.first()
        
        documents = Document.objects.filter(user=user)
        serializer = DocumentSerializer(
            documents,
            many=True,
            context={'request': request}
        )
        
        return Response(serializer.data, status=status.HTTP_200_OK)


class DocumentDeleteAPIView(APIView):
    """
    Delete a document and all its chunks
    """
    
    def delete(self, request, document_id):
        # TEMP: using first user (auth later)
        user = User.objects.first()
        
        document = get_object_or_404(Document, id=document_id, user=user)
        
        chunk_count = document.chunks.count()
        
        # Remove vectors from ChromaDB before deleting relational records.
        if chunk_count:
            VectorStore().delete_document_chunks(document.id)
        
        # Delete file from filesystem
        if document.file:
            if os.path.exists(document.file.path):
                os.remove(document.file.path)
        
        document.delete()
        
        return Response(
            {
                "message": "Document deleted successfully",
                "chunks_deleted": chunk_count
            },
            status=status.HTTP_200_OK
        )


class DocumentDetailAPIView(APIView):
    """
    Get details of a specific document
    """
    
    def get(self, request, document_id):
        # TEMP: using first user (auth later)
        user = User.objects.first()
        
        document = get_object_or_404(Document, id=document_id, user=user)
        serializer = DocumentSerializer(document, context={'request': request})
        
        return Response(serializer.data, status=status.HTTP_200_OK)
