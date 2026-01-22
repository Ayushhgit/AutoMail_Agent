"""Embedding generator for semantic search."""

from chromadb.utils import embedding_functions

from ..models import NormalizedProject


class ProjectEmbedder:
    """Generates embeddings for projects and queries using local ONNX model."""
    
    def __init__(self):
        # Use ChromaDB's default (all-MiniLM-L6-v2)
        self.ef = embedding_functions.DefaultEmbeddingFunction()
    
    def create_project_text(self, project: NormalizedProject) -> str:
        """
        Create rich text representation for embedding.
        
        Combines all project fields into a single searchable string.
        """
        return f"""
Project: {project.project_name}
Problem: {project.problem_statement}
Technologies: {', '.join(project.tech_stack)}
Contribution: {project.core_contribution}
Impact: {project.impact}
Domains: {', '.join(project.domains)}
Keywords: {', '.join(project.keywords)}
Complexity: {project.complexity_level.value}
        """.strip()
    
    async def embed_project(self, project: NormalizedProject) -> list[float]:
        """Generate embedding for a single project."""
        text = self.create_project_text(project)
        # ef returns list of embeddings, we want the first one
        return self.ef([text])[0]
    
    async def embed_projects(self, projects: list[NormalizedProject]) -> list[tuple[NormalizedProject, list[float]]]:
        """Generate embeddings for multiple projects."""
        results = []
        texts = [self.create_project_text(p) for p in projects]
        embeddings = self.ef(texts)
        
        for project, embedding in zip(projects, embeddings):
            results.append((project, embedding))
        return results
    
    async def embed_role_query(self, role: str, company: str, domain: str | None = None) -> list[float]:
        """
        Generate embedding for a role query.
        
        This is used to find relevant projects for a specific job role.
        """
        query = f"""
Job Role: {role}
Company: {company}
Domain/Industry: {domain or 'technology'}
Looking for candidate projects that demonstrate relevant skills and experience.
        """.strip()
        return self.ef([query])[0]
    
    async def embed_text(self, text: str) -> list[float]:
        """Generate embedding for arbitrary text."""
        return self.ef([text])[0]
