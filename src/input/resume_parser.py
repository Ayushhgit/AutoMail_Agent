"""Resume parser - PDF/DOCX to text extraction."""

from pathlib import Path
import fitz  # PyMuPDF
from rich.console import Console

console = Console()


class ResumeParseError(Exception):
    """Raised when resume parsing fails."""
    pass


class ResumeParser:
    """Extracts text content from resume files (PDF, DOCX, TXT)."""
    
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
    
    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        self._validate_file()
    
    def _validate_file(self):
        if not self.file_path.exists():
            raise FileNotFoundError(f"Resume file not found: {self.file_path}")
        
        if self.file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ResumeParseError(
                f"Unsupported file type: {self.file_path.suffix}. "
                f"Supported: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )
    
    def extract_text(self) -> str:
        """
        Extract text content from resume file.
        
        Returns:
            Extracted text content
        """
        ext = self.file_path.suffix.lower()
        
        if ext == ".pdf":
            return self._extract_from_pdf()
        elif ext in {".txt", ".md"}:
            return self._extract_from_text()
        else:
            raise ResumeParseError(f"Unhandled file type: {ext}")
    
    def _extract_from_pdf(self) -> str:
        """Extract text from PDF using PyMuPDF."""
        try:
            doc = fitz.open(self.file_path)
            text_parts = []
            
            for page_num, page in enumerate(doc):
                text = page.get_text("text")
                if text.strip():
                    text_parts.append(text)
            
            doc.close()
            
            full_text = "\n\n".join(text_parts)
            
            if not full_text.strip():
                raise ResumeParseError(
                    "PDF appears to be empty or image-based. "
                    "Please provide a text-based PDF or use a different format."
                )
            
            return self._clean_text(full_text)
            
        except fitz.FileDataError as e:
            raise ResumeParseError(f"Failed to read PDF: {e}")
    
    def _extract_from_text(self) -> str:
        """Extract text from plain text or markdown file."""
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            return self._clean_text(text)
        except UnicodeDecodeError:
            # Try alternative encoding
            with open(self.file_path, 'r', encoding='latin-1') as f:
                text = f.read()
            return self._clean_text(text)
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        # Remove excessive whitespace
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Normalize whitespace within line
            line = ' '.join(line.split())
            cleaned_lines.append(line)
        
        # Remove excessive blank lines
        result = []
        prev_blank = False
        
        for line in cleaned_lines:
            is_blank = not line.strip()
            if is_blank and prev_blank:
                continue
            result.append(line)
            prev_blank = is_blank
        
        return '\n'.join(result).strip()
    
    def get_word_count(self) -> int:
        """Get word count of resume."""
        text = self.extract_text()
        return len(text.split())


def parse_resume(file_path: str | Path) -> str:
    """Convenience function to parse resume."""
    parser = ResumeParser(file_path)
    return parser.extract_text()
