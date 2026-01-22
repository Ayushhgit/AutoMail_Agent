"""Role-Project matcher with LLM-based selection and reasoning."""

import json
from typing import Any

from ..models import NormalizedProject, ProjectSelection, RecipientRecord
from ..llm_client import LLMClient
from .embeddings import ProjectEmbedder
from .vector_store import ProjectVectorStore


ROLE_ANALYSIS_PROMPT = """
Analyze this job role and extract requirements:

Role: {role_title}
Company: {company_name}
Domain: {company_domain}

Return a JSON object with:
{{
    "required_skills": ["skill1", "skill2", "skill3"],
    "preferred_skills": ["skill1", "skill2"],
    "domain_keywords": ["keyword1", "keyword2"],
    "experience_level": "intern|junior|mid|senior",
    "role_description": "A paragraph describing the ideal candidate's background and what they should demonstrate"
}}

Be specific about technical skills based on the role title. For software roles, include languages, frameworks, and tools.
"""


SELECTION_REASONING_PROMPT = """
You are selecting which projects to highlight in a cold email for this job application.

ROLE: {role_title} at {company_name}
REQUIRED SKILLS: {required_skills}
DOMAIN: {company_domain}

CANDIDATE PROJECTS (ranked by semantic relevance):
{projects_json}

Your task:
1. Select exactly 2 projects that BEST demonstrate fit for this specific role
2. The projects should showcase different but complementary skills
3. Prefer projects with clear, quantifiable impact
4. Consider both technical skill match AND domain relevance

Return a JSON object:
{{
    "selected": ["{project_name_1}", "{project_name_2}"],
    "why_selected": "2-3 sentence reasoning explaining WHY these specific projects prove fit for THIS specific role. Be concrete about the skill connections.",
    "skill_alignments": [
        "{required_skill_1} → {project_that_demonstrates_it}",
        "{required_skill_2} → {project_that_demonstrates_it}"
    ]
}}

IMPORTANT: The "selected" array must contain EXACT project names from the list above.
"""


class RoleProjectMatcher:
    """Matches roles to most relevant projects with reasoning."""
    
    def __init__(
        self,
        llm_client: LLMClient | None = None,
        vector_store: ProjectVectorStore | None = None,
        embedder: ProjectEmbedder | None = None,
    ):
        from ..llm_client import get_llm_client
        self.llm = llm_client or get_llm_client()
        self.store = vector_store
        self.embedder = embedder or ProjectEmbedder(self.llm)
    
    async def analyze_role(
        self,
        role: str,
        company_name: str,
        company_domain: str | None
    ) -> dict[str, Any]:
        """Extract role requirements using LLM."""
        prompt = ROLE_ANALYSIS_PROMPT.format(
            role_title=role,
            company_name=company_name,
            company_domain=company_domain or "technology"
        )
        
        return await self.llm.generate(
            prompt=prompt,
            temperature=0.2,
            response_format={"type": "json_object"}
        )
    
    async def match(
        self,
        recipient: RecipientRecord,
        projects: list[NormalizedProject],
        use_vector_store: bool = True
    ) -> ProjectSelection:
        """
        Match role to best projects with full reasoning.
        
        Args:
            recipient: Target recipient with role info
            projects: All available projects
            use_vector_store: Whether to use vector store for retrieval
            
        Returns:
            ProjectSelection with top 2 projects and reasoning
        """
        # Step 1: Analyze role requirements
        role_info = await self.analyze_role(
            recipient.job_role,
            recipient.company_name,
            recipient.company_domain
        )
        
        required_skills = role_info.get("required_skills", [])
        
        # Step 2: Get candidate projects
        if use_vector_store and self.store and self.store.count > 0:
            # Use vector store for retrieval
            role_embedding = await self.embedder.embed_role_query(
                recipient.job_role,
                recipient.company_name,
                recipient.company_domain
            )
            candidates = await self.store.query(
                query_embedding=role_embedding,
                top_k=5,
                required_skills=required_skills
            )
        else:
            # Score projects directly without vector store
            candidates = await self._score_projects_directly(
                projects, required_skills, recipient.job_role
            )
        
        if len(candidates) < 1:
            # Fallback: use first two projects
            return ProjectSelection(
                selected_projects=projects[:2],
                relevance_scores={p.project_name: 0.5 for p in projects[:2]},
                why_selected="Selected based on available projects.",
                skill_alignments=[]
            )
        
        # Step 3: LLM-based final selection with reasoning
        projects_json = json.dumps([
            {
                "name": p.project_name,
                "problem": p.problem_statement,
                "tech": p.tech_stack,
                "contribution": p.core_contribution,
                "impact": p.impact,
                "domains": p.domains,
                "score": round(score, 3)
            }
            for p, score in candidates
        ], indent=2)
        
        selection = await self.llm.generate(
            prompt=SELECTION_REASONING_PROMPT.format(
                role_title=recipient.job_role,
                company_name=recipient.company_name,
                required_skills=", ".join(required_skills),
                company_domain=recipient.company_domain or "technology",
                projects_json=projects_json
            ),
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        
        # Build output
        selected_names = selection.get("selected", [])[:2]
        selected_projects = []
        
        for name in selected_names:
            for p, _ in candidates:
                if p.project_name == name:
                    selected_projects.append(p)
                    break
        
        # Fallback if LLM returned wrong names
        if len(selected_projects) < 2:
            for p, _ in candidates:
                if p not in selected_projects:
                    selected_projects.append(p)
                if len(selected_projects) >= 2:
                    break
        
        return ProjectSelection(
            selected_projects=selected_projects[:2],
            relevance_scores={p.project_name: s for p, s in candidates},
            why_selected=selection.get("why_selected", "Projects selected based on relevance."),
            skill_alignments=selection.get("skill_alignments", [])
        )
    
    async def _score_projects_directly(
        self,
        projects: list[NormalizedProject],
        required_skills: list[str],
        role: str
    ) -> list[tuple[NormalizedProject, float]]:
        """Score projects without vector store (fallback)."""
        scored = []
        
        for project in projects:
            # Simple skill overlap scoring
            project_skills = set(s.lower() for s in project.tech_stack + project.keywords)
            required_set = set(s.lower() for s in required_skills)
            
            if required_set:
                skill_score = len(project_skills & required_set) / len(required_set)
            else:
                skill_score = 0.5
            
            # Boost for domain match
            role_lower = role.lower()
            domain_boost = 0
            for domain in project.domains:
                if domain.lower() in role_lower or role_lower in domain.lower():
                    domain_boost = 0.2
                    break
            
            scored.append((project, skill_score + domain_boost))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:5]
