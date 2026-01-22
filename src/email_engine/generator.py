"""Email generator with project context injection."""

from ..models import EmailContext, GeneratedEmail, EmailTone
from ..llm_client import LLMClient


EMAIL_GENERATION_PROMPT = """
You are writing a cold email for an internship/job application.

=== RECIPIENT ===
HR/Recruiter: {hr_name}
Company: {company_name}
Role: {role}
Company Domain: {company_domain}

=== CANDIDATE ===
Name: {candidate_name}
Summary: {candidate_summary}
Key Skills: {key_skills}

=== SELECTED PROJECTS (YOU MUST REFERENCE AT LEAST ONE) ===

PROJECT 1:
{project_brief_1}

Full project details:
{project_1_json}

PROJECT 2:
{project_brief_2}

Full project details:
{project_2_json}

=== WHY THESE PROJECTS WERE SELECTED FOR THIS ROLE ===
{selection_reasoning}

=== SKILL ALIGNMENTS ===
{skill_alignments}

=== GENERATION RULES (STRICT - FOLLOW EXACTLY) ===

SUBJECT LINE:
- Maximum 60 characters
- Mention the role
- Optionally reference a project or key skill

BODY:
- Length: 120-180 words EXACTLY (count carefully)
- MUST mention at least ONE project BY NAME
- MUST tie the project to the role/company requirements
- MUST include a SPECIFIC technical contribution (not vague)
- Sound confident, human, and concise
- Include a clear call-to-action (request for call/interview)
- Mention availability

FORBIDDEN (DO NOT USE):
- Buzzwords: "passionate", "excited", "leverage", "dynamic", "synergy", "eager"
- Generic openers: "I hope this email finds you well", "I am writing to express"
- Excessive punctuation: "!!!", "???"
- ALL CAPS words
- Vague claims without evidence

TONE: {tone}

=== OUTPUT FORMAT (JSON) ===
{{
    "subject": "Subject line here (max 60 chars)",
    "body": "Email body here (120-180 words)",
    "projects_mentioned": ["ProjectName1"],
    "word_count": <actual word count of body>
}}

Return ONLY valid JSON.
"""


QUALITY_CHECK_PHRASES = [
    "passionate",
    "excited to",
    "I hope this finds you",
    "synergy",
    "leverage",
    "dynamic",
    "eager",
    "!!",
]


class EmailGenerationError(Exception):
    """Raised when email generation fails."""
    pass


class EmailGenerator:
    """Generates personalized emails with mandatory project context."""
    
    def __init__(self, llm_client: LLMClient | None = None):
        from ..llm_client import get_llm_client
        self.llm = llm_client or get_llm_client()
    
    async def generate(
        self,
        context: EmailContext,
        tone: EmailTone = EmailTone.SEMIFORMAL,
        max_attempts: int = 3
    ) -> GeneratedEmail:
        """
        Generate email with full project context injection.
        
        Args:
            context: Assembled email context
            tone: Email tone preset
            max_attempts: Max generation attempts
            
        Returns:
            GeneratedEmail with subject, body, and metadata
        """
        # Validate we have projects
        if not context.full_projects:
            raise EmailGenerationError("Cannot generate email without project context")
        
        from .context import ContextAssembler
        assembler = ContextAssembler()
        template_vars = assembler.format_for_prompt(context)
        template_vars["tone"] = tone.value
        
        prompt = EMAIL_GENERATION_PROMPT.format(**template_vars)
        
        # Generate with quality retries
        last_error = None
        
        for attempt in range(max_attempts):
            try:
                response = await self.llm.generate(
                    prompt=prompt,
                    temperature=0.6 + (attempt * 0.1),  # Increase creativity on retry
                    response_format={"type": "json_object"}
                )
                
                # Validate response
                email = self._validate_response(response, context)
                return email
                
            except (ValueError, KeyError) as e:
                last_error = e
                continue
        
        raise EmailGenerationError(
            f"Failed to generate quality email after {max_attempts} attempts: {last_error}"
        )
    
    def _validate_response(
        self,
        response: dict,
        context: EmailContext
    ) -> GeneratedEmail:
        """Validate LLM response meets quality requirements."""
        subject = response.get("subject", "")
        body = response.get("body", "")
        projects_mentioned = response.get("projects_mentioned", [])
        
        # Validate subject length
        if len(subject) > 80:
            raise ValueError(f"Subject too long: {len(subject)} chars")
        
        if not subject:
            raise ValueError("Empty subject")
        
        # Validate body word count
        word_count = len(body.split())
        if word_count < 100:
            raise ValueError(f"Body too short: {word_count} words")
        if word_count > 200:
            raise ValueError(f"Body too long: {word_count} words")
        
        # Validate project mention
        if not projects_mentioned:
            # Check if any project name appears in body
            project_names = [p.project_name for p in context.full_projects]
            mentioned = [name for name in project_names if name.lower() in body.lower()]
            if not mentioned:
                raise ValueError("No project mentioned in email body")
            projects_mentioned = mentioned
        
        # Check for forbidden phrases
        body_lower = body.lower()
        for phrase in QUALITY_CHECK_PHRASES:
            if phrase.lower() in body_lower:
                raise ValueError(f"Forbidden phrase detected: '{phrase}'")
        
        return GeneratedEmail(
            subject=subject,
            body=body,
            projects_mentioned=projects_mentioned,
            word_count=word_count
        )
    
    async def generate_batch(
        self,
        contexts: list[EmailContext],
        tone: EmailTone = EmailTone.SEMIFORMAL
    ) -> list[tuple[EmailContext, GeneratedEmail | Exception]]:
        """Generate emails for multiple contexts."""
        results = []
        
        for context in contexts:
            try:
                email = await self.generate(context, tone)
                results.append((context, email))
            except Exception as e:
                results.append((context, e))
        
        return results
