"""Context assembler for email generation."""

from ..models import (
    ResumeProfile,
    ProjectSelection,
    RecipientRecord,
    EmailContext,
    NormalizedProject,
)


class ContextAssembler:
    """Assembles LLM context with full project awareness."""
    
    def __init__(self, max_project_summary_words: int = 40):
        self.max_words = max_project_summary_words
    
    def create_project_brief(self, project: NormalizedProject) -> str:
        """
        Create ≤40 word project summary for context injection.
        
        Focus on: name, contribution, tech, impact
        """
        # Build brief focusing on most important elements
        tech_str = ", ".join(project.tech_stack[:3])
        
        brief = (
            f"{project.project_name}: {project.core_contribution} "
            f"Built with {tech_str}. "
            f"Impact: {project.impact}"
        )
        
        # Truncate to max words
        words = brief.split()
        if len(words) > self.max_words:
            brief = " ".join(words[:self.max_words]) + "..."
        
        return brief
    
    def assemble(
        self,
        resume: ResumeProfile,
        selection: ProjectSelection,
        recipient: RecipientRecord
    ) -> EmailContext:
        """
        Assemble full context for email generation.
        
        Context Packing Rules:
        - Max 2 projects
        - Each project brief ≤ 40 words
        - Must include specific contributions
        """
        # Create concise project briefs
        project_briefs = [
            self.create_project_brief(p)
            for p in selection.selected_projects[:2]
        ]
        
        # Get top skills
        key_skills = resume.skills[:6]
        
        return EmailContext(
            # Recipient context
            hr_name=recipient.hr_name,
            company_name=recipient.company_name,
            role=recipient.job_role,
            company_domain=recipient.company_domain,
            
            # Candidate context  
            candidate_name=resume.candidate_name,
            candidate_summary=resume.summary,
            key_skills=key_skills,
            
            # Project context (CRITICAL)
            project_briefs=project_briefs,
            project_selection_reasoning=selection.why_selected,
            skill_alignments=selection.skill_alignments,
            
            # Full project objects for detailed reference
            full_projects=selection.selected_projects[:2],
        )
    
    def format_for_prompt(self, context: EmailContext) -> dict[str, str]:
        """Format context as template variables for prompt."""
        return {
            "hr_name": context.hr_name,
            "company_name": context.company_name,
            "role": context.role,
            "company_domain": context.company_domain or "technology",
            "candidate_name": context.candidate_name,
            "candidate_summary": context.candidate_summary,
            "key_skills": ", ".join(context.key_skills),
            "project_brief_1": context.project_briefs[0] if context.project_briefs else "",
            "project_brief_2": context.project_briefs[1] if len(context.project_briefs) > 1 else "",
            "project_1_json": context.full_projects[0].model_dump_json() if context.full_projects else "{}",
            "project_2_json": context.full_projects[1].model_dump_json() if len(context.full_projects) > 1 else "{}",
            "selection_reasoning": context.project_selection_reasoning,
            "skill_alignments": "\n".join(context.skill_alignments),
        }
