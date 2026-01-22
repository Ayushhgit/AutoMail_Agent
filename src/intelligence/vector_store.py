"""Vector store for project embeddings using ChromaDB."""

import json
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings

from ..models import NormalizedProject
from ..config import get_settings
from .embeddings import ProjectEmbedder


class ProjectVectorStore:
    """ChromaDB-backed vector store for project semantic search."""
    
    COLLECTION_NAME = "projects"
    
    def __init__(self, persist_dir: str | None = None):
        settings = get_settings()
        self.persist_dir = persist_dir or settings.vector_store_path
        
        # Ensure directory exists
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    
    async def add_projects(
        self,
        projects: list[NormalizedProject],
        embedder: ProjectEmbedder
    ) -> int:
        """
        Index all projects with embeddings and metadata.
        
        Args:
            projects: List of normalized projects
            embedder: ProjectEmbedder instance
            
        Returns:
            Number of projects indexed
        """
        ids = []
        embeddings = []
        metadatas = []
        documents = []
        
        for i, project in enumerate(projects):
            # Generate unique ID
            project_id = f"proj_{i}_{project.project_name[:20].replace(' ', '_')}"
            project.embedding_id = project_id
            
            # Generate embedding
            embedding = await embedder.embed_project(project)
            
            # Prepare metadata for filtering
            metadata = {
                "tech_stack": ",".join(project.tech_stack),
                "domains": ",".join(project.domains),
                "complexity": project.complexity_level.value,
                "keywords": ",".join(project.keywords),
                "project_name": project.project_name,
            }
            
            ids.append(project_id)
            embeddings.append(embedding)
            metadatas.append(metadata)
            documents.append(project.model_dump_json())
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )
        
        return len(ids)
    
    async def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        required_skills: list[str] | None = None,
    ) -> list[tuple[NormalizedProject, float]]:
        """
        Query for relevant projects.
        
        Args:
            query_embedding: Embedding vector for role/query
            top_k: Number of results to return
            required_skills: Optional list of skills to boost matching
            
        Returns:
            List of (project, similarity_score) tuples, sorted by relevance
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k * 2, self.collection.count()),  # Get extra for re-ranking
            include=["documents", "distances", "metadatas"]
        )
        
        if not results["documents"] or not results["documents"][0]:
            return []
        
        projects_with_scores = []
        
        for doc, distance, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0]
        ):
            try:
                project = NormalizedProject.model_validate_json(doc)
                
                # Convert distance to similarity (cosine distance -> similarity)
                similarity = 1 - distance
                
                # Boost score based on skill overlap if skills provided
                if required_skills:
                    skill_boost = self._compute_skill_overlap(
                        meta.get("tech_stack", "").split(","),
                        required_skills
                    )
                    # Weighted combination: 60% semantic, 40% skill overlap
                    final_score = (similarity * 0.6) + (skill_boost * 0.4)
                else:
                    final_score = similarity
                
                projects_with_scores.append((project, final_score))
                
            except Exception as e:
                print(f"Warning: Failed to parse project from store: {e}")
                continue
        
        # Sort by final score and return top_k
        projects_with_scores.sort(key=lambda x: x[1], reverse=True)
        return projects_with_scores[:top_k]
    
    def _compute_skill_overlap(
        self,
        project_skills: list[str],
        required_skills: list[str]
    ) -> float:
        """Compute normalized skill overlap between project and requirements."""
        if not required_skills:
            return 0.0
        
        project_set = {s.lower().strip() for s in project_skills if s}
        required_set = {s.lower().strip() for s in required_skills if s}
        
        if not required_set:
            return 0.0
        
        overlap = len(project_set & required_set)
        return overlap / len(required_set)
    
    def clear(self):
        """Clear all projects from the store."""
        self.client.delete_collection(self.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    
    @property
    def count(self) -> int:
        """Get number of projects in store."""
        return self.collection.count()
