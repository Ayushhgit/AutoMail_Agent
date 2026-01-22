"""Core data models for the mail agent system."""

from pydantic import BaseModel, Field, EmailStr, field_validator
from typing import Optional
from enum import Enum


class ComplexityLevel(str, Enum):
    """Project complexity levels."""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    RESEARCH = "research"


class EmailTone(str, Enum):
    """Email tone presets."""
    FORMAL = "formal"
    SEMIFORMAL = "semiformal"
    ENTHUSIASTIC = "enthusiastic"


class NormalizedProject(BaseModel):
    """Structured project representation for LLM consumption."""
    
    project_name: str = Field(..., description="Clear, descriptive name")
    problem_statement: str = Field(..., max_length=300,
        description="What problem does this solve?")
    tech_stack: list[str] = Field(..., min_length=1,
        description="Technologies, frameworks, tools used")
    core_contribution: str = Field(..., max_length=200,
        description="What YOU specifically built/did")
    impact: str = Field(..., max_length=150,
        description="Quantifiable outcome or result")
    domains: list[str] = Field(default_factory=list,
        description="e.g., ['payments', 'ML', 'distributed-systems']")
    complexity_level: ComplexityLevel = Field(default=ComplexityLevel.INTERMEDIATE)
    keywords: list[str] = Field(default_factory=list, min_length=3,
        description="Semantic tags for retrieval")
    
    # Set after embedding
    embedding_id: str | None = None


class ResumeProfile(BaseModel):
    """Complete parsed resume profile."""
    
    candidate_name: str
    summary: str = Field(..., max_length=400, description="2-3 sentence pitch")
    skills: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    experience_years: float = Field(default=0.0, ge=0.0)
    projects: list[NormalizedProject] = Field(..., min_length=1,
        description="MANDATORY: All projects from resume")
    education: str = Field(default="")
    
    @property
    def all_tech(self) -> list[str]:
        """All technologies from skills and projects."""
        tech = set(self.skills + self.tools)
        for p in self.projects:
            tech.update(p.tech_stack)
        return list(tech)


class RecipientRecord(BaseModel):
    """Single recipient from CSV."""
    
    company_name: str
    hr_name: str
    email: EmailStr
    job_role: str
    company_domain: str | None = None
    
    @field_validator('company_name', 'hr_name', 'job_role')
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('Field cannot be empty')
        return v.strip()
    
    @field_validator('company_domain', mode='before')
    @classmethod
    def normalize_domain(cls, v: Optional[str]) -> Optional[str]:
        if v:
            v = v.lower().strip()
            v = v.replace('https://', '').replace('http://', '').rstrip('/')
            return v if v else None
        return None


class ProjectSelection(BaseModel):
    """Output of role-project matching."""
    
    selected_projects: list[NormalizedProject] = Field(..., max_length=2)
    relevance_scores: dict[str, float] = Field(default_factory=dict)
    why_selected: str = Field(..., description="Reasoning trace for selection")
    skill_alignments: list[str] = Field(default_factory=list)


class EmailContext(BaseModel):
    """Assembled context for email generation."""
    
    # Recipient
    hr_name: str
    company_name: str
    role: str
    company_domain: str | None
    
    # Candidate
    candidate_name: str
    candidate_summary: str
    key_skills: list[str]
    
    # Projects (CRITICAL)
    project_briefs: list[str]
    project_selection_reasoning: str
    skill_alignments: list[str]
    full_projects: list[NormalizedProject]


class GeneratedEmail(BaseModel):
    """Generated email output."""
    
    subject: str = Field(..., max_length=80)
    body: str
    projects_mentioned: list[str] = Field(default_factory=list)
    word_count: int = Field(default=0)
    
    @field_validator('body')
    @classmethod
    def validate_word_count(cls, v: str) -> str:
        word_count = len(v.split())
        if word_count > 200:
            raise ValueError(f"Email body too long: {word_count} words (max 180)")
        return v


class EmailJob(BaseModel):
    """Email job for queue processing."""
    
    id: str
    recipient: RecipientRecord
    email: GeneratedEmail
    resume_path: str
    status: str = "pending"
    attempts: int = 0
    error: str | None = None
