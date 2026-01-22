"""Project extractor - LLM-based project parsing from resume text."""

import json
from typing import Any

from ..models import NormalizedProject, ResumeProfile, ComplexityLevel
from ..llm_client import LLMClient


RESUME_EXTRACTION_PROMPT = """
You are an expert resume parser. Extract structured information from this resume with special attention to PROJECTS.

<resume>
{resume_text}
</resume>

Extract and return a JSON object with these exact fields:
{{
    "candidate_name": "Full name",
    "summary": "2-3 sentence professional summary (max 300 chars)",
    "skills": ["technical skill 1", "technical skill 2", ...],
    "tools": ["tool/platform 1", "tool/platform 2", ...],
    "experience_years": 0.0,
    "education": "Degree, Institution, Year",
    "projects": [
        {{
            "project_name": "Clear descriptive name (not 'Project 1')",
            "problem_statement": "What problem this solves (1-2 sentences, max 200 chars)",
            "tech_stack": ["technology1", "framework2", "tool3"],
            "core_contribution": "What the candidate specifically built/did (max 150 chars)",
            "impact": "Quantifiable outcome or metric (max 100 chars, use 'Not specified' if unclear)",
            "domains": ["domain1", "domain2"],
            "complexity_level": "beginner|intermediate|advanced|research",
            "keywords": ["keyword1", "keyword2", "keyword3", "keyword4", "keyword5"]
        }}
    ]
}}

CRITICAL RULES:
1. Extract EVERY project mentioned (coursework, personal, professional, hackathon)
2. Be SPECIFIC about core_contribution - what did THEY build, not what the project does
3. If impact is not stated, infer from context or write "Not specified"
4. domains should be industry/technical areas like: "fintech", "ML", "devtools", "e-commerce", "healthcare"
5. keywords should be 5-10 semantic tags useful for search
6. complexity_level: intern/student projects = beginner/intermediate, significant systems = advanced

Return ONLY valid JSON, no markdown formatting.
"""


class ProjectExtractor:
    """Extracts structured projects and profile from resume text using LLM."""
    
    def __init__(self, llm_client: LLMClient | None = None):
        from ..llm_client import get_llm_client
        self.llm = llm_client or get_llm_client()
    
    async def extract(self, resume_text: str) -> ResumeProfile:
        """
        Extract complete profile with normalized projects from resume.
        
        Args:
            resume_text: Raw text from resume
            
        Returns:
            ResumeProfile with all projects normalized
        """
        prompt = RESUME_EXTRACTION_PROMPT.format(resume_text=resume_text)
        
        response = await self.llm.generate(
            prompt=prompt,
            system_prompt="You are a precise resume parser. Return only valid JSON.",
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        
        return self._parse_response(response)
    
    def _parse_response(self, data: dict[str, Any]) -> ResumeProfile:
        """Parse LLM response into ResumeProfile."""
        # Parse projects
        projects = []
        for proj_data in data.get("projects", []):
            try:
                # Handle complexity level
                complexity = proj_data.get("complexity_level", "intermediate")
                if complexity not in [e.value for e in ComplexityLevel]:
                    complexity = "intermediate"
                
                project = NormalizedProject(
                    project_name=proj_data.get("project_name", "Unnamed Project"),
                    problem_statement=proj_data.get("problem_statement", "")[:300],
                    tech_stack=proj_data.get("tech_stack", []),
                    core_contribution=proj_data.get("core_contribution", "")[:200],
                    impact=proj_data.get("impact", "Not specified")[:150],
                    domains=proj_data.get("domains", []),
                    complexity_level=ComplexityLevel(complexity),
                    keywords=proj_data.get("keywords", ["general"])[:10],
                )
                projects.append(project)
            except Exception as e:
                # Log but continue with other projects
                print(f"Warning: Failed to parse project: {e}")
                continue
        
        if not projects:
            raise ValueError("No valid projects extracted from resume")
        
        return ResumeProfile(
            candidate_name=data.get("candidate_name", "Unknown"),
            summary=data.get("summary", "")[:400],
            skills=data.get("skills", []),
            tools=data.get("tools", []),
            experience_years=float(data.get("experience_years", 0)),
            projects=projects,
            education=data.get("education", ""),
        )
    
    async def extract_projects_only(self, resume_text: str) -> list[NormalizedProject]:
        """Extract only projects from resume."""
        profile = await self.extract(resume_text)
        return profile.projects
