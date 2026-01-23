from rest_framework import serializers
from .models import Document, DocumentChunk


class DocumentSerializer(serializers.ModelSerializer):
    """
    Serializer for Document model
    """
    file_url = serializers.SerializerMethodField()
    file_size_mb = serializers.SerializerMethodField()
    
    class Meta:
        model = Document
        fields = [
            'id',
            'title',
            'file',
            'file_url',
            'file_type',
            'upload_date',
            'processed',
            'chunk_count',
            'file_size',
            'file_size_mb'
        ]
        read_only_fields = ['id', 'upload_date', 'processed', 'chunk_count', 'file_size']
    
    def get_file_url(self, obj):
        if obj.file:
            request = self.context.get('request')
            if request:
                return request.build_absolute_uri(obj.file.url)
        return None
    
    def get_file_size_mb(self, obj):
        if obj.file_size:
            return round(obj.file_size / (1024 * 1024), 2)
        return 0


class DocumentChunkSerializer(serializers.ModelSerializer):
    """
    Serializer for DocumentChunk model
    """
    class Meta:
        model = DocumentChunk
        fields = [
            'id',
            'document',
            'chunk_index',
            'text_content',
            'metadata',
            'embedding_id'
        ]
        read_only_fields = ['id']
