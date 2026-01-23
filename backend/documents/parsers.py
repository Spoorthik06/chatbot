import os
from PyPDF2 import PdfReader


class DocumentParser:
    """
    Parse different document formats and extract text
    """
    
    @staticmethod
    def parse_pdf(file_path):
        """
        Extract text from PDF file
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            str: Extracted text content
        """
        try:
            reader = PdfReader(file_path)
            text = ""
            
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n\n"
            
            return text.strip()
        except Exception as e:
            raise Exception(f"Error parsing PDF: {str(e)}")
    
    @staticmethod
    def parse_txt(file_path):
        """
        Extract text from TXT file
        
        Args:
            file_path: Path to TXT file
            
        Returns:
            str: File content
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read().strip()
        except Exception as e:
            raise Exception(f"Error parsing TXT: {str(e)}")
    
    @staticmethod
    def parse_document(file_path, file_type):
        """
        Parse document based on file type
        
        Args:
            file_path: Path to document
            file_type: Type of file ('pdf' or 'txt')
            
        Returns:
            str: Extracted text
        """
        if file_type == 'pdf':
            return DocumentParser.parse_pdf(file_path)
        elif file_type == 'txt':
            return DocumentParser.parse_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
