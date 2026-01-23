from django.db import models
from django.conf import settings


class Document(models.Model):
    """
    Stores uploaded documents (PDFs, TXT files)
    """
    FILE_TYPE_CHOICES = (
        ('pdf', 'PDF'),
        ('txt', 'Text File'),
    )
    
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='documents'
    )
    
    title = models.CharField(max_length=255)
    file = models.FileField(upload_to='documents/')
    file_type = models.CharField(max_length=10, choices=FILE_TYPE_CHOICES)
    upload_date = models.DateTimeField(auto_now_add=True)
    processed = models.BooleanField(default=False)
    chunk_count = models.IntegerField(default=0)
    file_size = models.IntegerField(default=0)  # in bytes
    
    class Meta:
        ordering = ['-upload_date']
    
    def __str__(self):
        return f"{self.title} ({self.file_type})"


class DocumentChunk(models.Model):
    """
    Stores individual chunks from processed documents
    """
    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name='chunks'
    )
    
    chunk_index = models.IntegerField()
    text_content = models.TextField()
    
    # Metadata stored as JSON
    metadata = models.JSONField(default=dict)
    
    # Reference to ChromaDB vector ID
    embedding_id = models.CharField(max_length=100, unique=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['document', 'chunk_index']
        unique_together = ['document', 'chunk_index']
    
    def __str__(self):
        return f"Chunk {self.chunk_index} of {self.document.title}"
