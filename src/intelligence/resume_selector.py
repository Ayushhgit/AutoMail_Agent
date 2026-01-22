"""Resume selector for multi-resume support."""

from pathlib import Path
from typing import NamedTuple
import asyncio
from rich.console import Console

from ..input.resume_parser import ResumeParser
from .embeddings import ProjectEmbedder

console = Console()


class ResumeCandidate(NamedTuple):
    path: Path
    text: str
    embedding: list[float]


class ResumeSelector:
    """Selects the most relevant resume for a job role."""
    
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.embedder = ProjectEmbedder()
        self.candidates: list[ResumeCandidate] = []
        
        if not self.directory.exists() or not self.directory.is_dir():
            raise ValueError(f"Invalid resume directory: {self.directory}")

    async def load_resumes(self):
        """Scan directory and index all resumes."""
        files = list(self.directory.glob("*.pdf")) + \
                list(self.directory.glob("*.txt")) + \
                list(self.directory.glob("*.md"))
        
        if not files:
            raise ValueError(f"No resume files found in {self.directory}")
            
        console.print(f"[dim]Indexing {len(files)} resumes...[/]")
        
        for file_path in files:
            try:
                parser = ResumeParser(file_path)
                text = parser.extract_text()
                # We use the raw text for embedding
                # In strict terms, we might want to summarize it first, but raw text works for semantic match
                # Truncate if too long? embeddings usually handle chunks or truncate. 
                # Local string embedding usually handles reasonable length.
                
                # Check for "project memory" files which might not be resumes?
                # User said "resume in pdf format".
                
                embedding = await self.embedder.embed_text(text)
                self.candidates.append(ResumeCandidate(file_path, text, embedding))
                
            except Exception as e:
                console.print(f"[yellow]Skipping {file_path.name}: {e}[/]")
        
        if not self.candidates:
            raise ValueError("No valid resumes could be indexed.")
        
        console.print(f"[green]✓ Indexed {len(self.candidates)} resumes[/]")

    async def select_best_match(self, job_role: str, company: str) -> Path:
        """Select the best resume path for the given role."""
        if not self.candidates:
            await self.load_resumes()
            
        # Create query embedding
        query = f"Resume for {job_role} at {company}"
        query_emb = await self.embedder.embed_text(query)
        
        # Simple cosine similarity
        best_score = -1.0
        best_candidate = None
        
        import numpy as np
        
        # Normalize query? Chroma embeddings usually normalized? 
        # Checking cosine similarity manually.
        
        def cosine_similarity(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        
        for cand in self.candidates:
            score = cosine_similarity(query_emb, cand.embedding)
            if score > best_score:
                best_score = score
                best_candidate = cand
        
        return best_candidate.path
        
    async def get_text_for_path(self, path: Path) -> str:
        """Get the cached text for a specific resume path."""
        for cand in self.candidates:
            if cand.path == path:
                return cand.text
        # Fallback if not found (shouldn't happen)
        return ResumeParser(path).extract_text()
