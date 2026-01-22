"""Main CLI for Mail Agent."""

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich import print as rprint

app = typer.Typer(
    name="mail-agent",
    help="Project-aware automated outreach system",
    no_args_is_help=True,
)

console = Console()


def run_async(coro):
    """Run async function in sync context."""
    return asyncio.get_event_loop().run_until_complete(coro)


@app.command()
def preview(
    csv_file: Path = typer.Argument(..., help="Path to CSV file with recipients"),
    resume: Path = typer.Argument(..., help="Path to resume file (PDF/TXT)"),
    limit: int = typer.Option(3, "--limit", "-n", help="Number of emails to preview"),
    tone: str = typer.Option("semiformal", "--tone", "-t", help="Email tone: formal/semiformal/enthusiastic"),
):
    """
    Preview generated emails without sending.
    
    This is the recommended first step to review email quality.
    """
    run_async(_preview(csv_file, resume, limit, tone))


async def _preview(csv_file: Path, resume: Path, limit: int, tone: str):
    from .input import CSVProcessor, ResumeParser
    from .intelligence import ProjectExtractor, ProjectEmbedder, ProjectVectorStore, RoleProjectMatcher, ResumeSelector
    from .email_engine import ContextAssembler, EmailGenerator
    from .models import EmailTone
    
    console.print(Panel.fit("📧 Mail Agent - Preview Mode", style="bold blue"))
    
    # Parse tone
    try:
        email_tone = EmailTone(tone.lower())
    except ValueError:
        console.print(f"[red]Invalid tone: {tone}. Use formal/semiformal/enthusiastic[/]")
        raise typer.Exit(1)
    
    # Step 1: Parse resume(s) and extract projects
    all_projects = []
    candidate_profile = None
    
    if resume.is_dir():
        console.print(f"[bold blue]Detected resume directory: {resume}[/]")
        selector = ResumeSelector(resume)
        await selector.load_resumes()
        
        with console.status("[bold green]Extracting projects from all resumes..."):
            extractor = ProjectExtractor()
            for cand in selector.candidates:
                profile = await extractor.extract(cand.text)
                all_projects.extend(profile.projects)
                if not candidate_profile:
                    candidate_profile = profile
            console.print(f"[green]✓ Extracted {len(all_projects)} projects from {len(selector.candidates)} resumes[/]")
            
    else:
        # Single file mode
        selector = None
        with console.status("[bold green]Parsing resume..."):
            parser = ResumeParser(resume)
            resume_text = parser.extract_text()
            console.print(f"[green]✓ Resume parsed ({parser.get_word_count()} words)[/]")
        
        with console.status("[bold green]Extracting projects from resume..."):
            extractor = ProjectExtractor()
            candidate_profile = await extractor.extract(resume_text)
            all_projects = candidate_profile.projects
            console.print(f"[green]✓ Extracted {len(all_projects)} projects[/]")
    
    if not candidate_profile: # Should not happen if resumes exist
         console.print("[red]No candidate profile found.[/]")
         raise typer.Exit(1)
         
    profile = candidate_profile # Use first profile for basic info (name etc)
    profile.projects = all_projects # Update with all projects
    
    # Show projects
    console.print("\n[bold]Detected Projects:[/]")
    for i, proj in enumerate(profile.projects, 1):
        console.print(f"  {i}. [cyan]{proj.project_name}[/] ({', '.join(proj.tech_stack[:3])})")
    console.print()
    
    # Step 3: Index projects
    with console.status("[bold green]Indexing projects for semantic search..."):
        embedder = ProjectEmbedder()
        store = ProjectVectorStore()
        store.clear()  # Fresh index for this session
        await store.add_projects(profile.projects, embedder)
        console.print(f"[green]✓ Indexed {store.count} projects in vector store[/]")
    
    # Step 4: Process CSV
    csv_processor = CSVProcessor(csv_file)
    recipients = list(csv_processor.process(skip_invalid=True))
    console.print(f"[green]✓ Loaded {len(recipients)} recipients[/]\n")
    
    # Step 5: Generate preview emails
    matcher = RoleProjectMatcher(vector_store=store, embedder=embedder)
    assembler = ContextAssembler()
    generator = EmailGenerator()
    
    previewed = 0
    for recipient in recipients[:limit]:
        selection_status_msg = f"Matching projects for {recipient.job_role}..."
        selected_resume_name = resume.name
        
        if selector:
            with console.status(f"[bold green]Selecting best resume for {recipient.job_role}..."):
                best_resume_path = await selector.select_best_match(recipient.job_role, recipient.company_name)
                selected_resume_name = best_resume_path.name
            
        console.print(Panel.fit(
            f"[bold]{recipient.company_name}[/] - {recipient.job_role}\nResume: [yellow]{selected_resume_name}[/]",
            title=f"Email {previewed + 1}",
            style="blue"
        ))
        
        with console.status(f"[bold green]Matching projects for {recipient.job_role}..."):
            selection = await matcher.match(recipient, profile.projects)
        
        console.print(f"  [dim]Selected projects:[/] {', '.join(p.project_name for p in selection.selected_projects)}")
        console.print(f"  [dim]Reasoning:[/] {selection.why_selected[:100]}...")
        console.print()
        
        context = assembler.assemble(profile, selection, recipient)
        
        with console.status("[bold green]Generating email..."):
            try:
                email = await generator.generate(context, email_tone)
            except Exception as e:
                console.print(f"[red]Failed to generate: {e}[/]")
                continue
        
        # Display email
        console.print(f"  [bold]To:[/] {recipient.hr_name} <{recipient.email}>")
        console.print(f"  [bold]Subject:[/] {email.subject}")
        console.print(f"  [bold]Body ([/]{email.word_count} words[bold]):[/]")
        console.print(Panel(email.body, style="white"))
        console.print()
        
        previewed += 1
    
    console.print(f"[bold green]✓ Previewed {previewed} emails[/]")
    console.print("[dim]Run with 'send' command to actually send emails.[/]")


@app.command()
def send(
    csv_file: Path = typer.Argument(..., help="Path to CSV file with recipients"),
    resume: Path = typer.Argument(..., help="Path to resume file (PDF/TXT)"),
    tone: str = typer.Option("semiformal", "--tone", "-t", help="Email tone"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Generate but don't send"),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", help="Limit number of emails"),
    delay: float = typer.Option(5.0, "--delay", "-d", help="Seconds between emails"),
    interactive: bool = typer.Option(False, "--interactive", "-i", help="Ask for approval for each email"),
):
    """
    Generate and send personalized emails.
    
    Use --dry-run to test without actually sending.
    """
    run_async(_send(csv_file, resume, tone, dry_run, limit, delay, interactive))


async def _send(
    csv_file: Path, 
    resume: Path, 
    tone: str,
    dry_run: bool,
    limit: Optional[int],
    delay: float,
    interactive: bool
):
    from .input import CSVProcessor, ResumeParser
    from .intelligence import ProjectExtractor, ProjectEmbedder, ProjectVectorStore, RoleProjectMatcher, ResumeSelector
    from .email_engine import ContextAssembler, EmailGenerator
    from .sending import SMTPProvider, EmailQueue
    from .models import EmailTone
    
    mode = "DRY RUN" if dry_run else "SEND"
    console.print(Panel.fit(f"📧 Mail Agent - {mode} Mode", style="bold {'yellow' if dry_run else 'red'}"))
    
    email_tone = EmailTone(tone.lower())
    
    # Parse resume and extract projects
    # Parse resume and extract projects
    all_projects = []
    candidate_profile = None
    selector = None
    
    if resume.is_dir():
        console.print(f"[bold blue]Detected resume directory: {resume}[/]")
        selector = ResumeSelector(resume)
        await selector.load_resumes()
        
        with console.status("[bold green]Extracting projects from all resumes..."):
            extractor = ProjectExtractor()
            for cand in selector.candidates:
                profile = await extractor.extract(cand.text)
                all_projects.extend(profile.projects)
                if not candidate_profile:
                    candidate_profile = profile
            console.print(f"[green]✓ Extracted {len(all_projects)} projects from {len(selector.candidates)} resumes[/]")
            
    else:
        with console.status("[bold green]Processing resume..."):
            parser = ResumeParser(resume)
            resume_text = parser.extract_text()
            
            extractor = ProjectExtractor()
            candidate_profile = await extractor.extract(resume_text)
            all_projects = candidate_profile.projects
            console.print(f"[green]✓ Extracted {len(all_projects)} projects[/]")
            
    if not candidate_profile:
         console.print("[red]No candidate profile found.[/]")
         raise typer.Exit(1)
         
    profile = candidate_profile
    profile.projects = all_projects
    
    # Index projects
    with console.status("[bold green]Indexing projects..."):
        embedder = ProjectEmbedder()
        store = ProjectVectorStore()
        store.clear()
        await store.add_projects(profile.projects, embedder)
    
    # Load recipients
    csv_processor = CSVProcessor(csv_file)
    recipients = list(csv_processor.process(skip_invalid=True))
    if limit:
        recipients = recipients[:limit]
    console.print(f"[green]✓ Processing {len(recipients)} recipients[/]\n")
    
    # Generate all emails
    matcher = RoleProjectMatcher(vector_store=store, embedder=embedder)
    assembler = ContextAssembler()
    generator = EmailGenerator()
    
    generated = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Generating emails...", total=len(recipients))
        
        for recipient in recipients:
            try:
                # Select resume
                resume_path = resume
                if selector:
                    resume_path = await selector.select_best_match(recipient.job_role, recipient.company_name)
                    
                selection = await matcher.match(recipient, profile.projects)
                context = assembler.assemble(profile, selection, recipient)
                email = await generator.generate(context, email_tone)
                generated.append((recipient, email, resume_path))
                progress.advance(task)
            except Exception as e:
                console.print(f"[red]Failed for {recipient.company_name}: {e}[/]")
    
    console.print(f"\n[green]✓ Generated {len(generated)} emails[/]")
    
    # Interactive Approval Mode
    if interactive and generated:
        console.print(Panel.fit("🔍 Interactive Approval Mode", style="bold yellow"))
        approved_generated = []
        
        for i, (recipient, email, r_path) in enumerate(generated, 1):
            console.print(f"\n[bold]Email {i}/{len(generated)}[/]")
            console.print(f"  [bold]To:[/] {recipient.hr_name} <{recipient.email}>")
            console.print(f"  [bold]Subject:[/] {email.subject}")
            console.print(f"  [bold]Resume:[/] {Path(r_path).name}")
            console.print(f"  [bold]Body Preview:[/] {email.body[:200]}...")
            
            if typer.confirm("  Approve this email?"):
                approved_generated.append((recipient, email, r_path))
                console.print("  [green]✓ Approved[/]")
            else:
                console.print("  [red]✗ Skipped[/]")
                
        generated = approved_generated
        console.print(f"\n[green]✓ {len(generated)} emails approved for sending[/]")
        
        if not generated:
            console.print("[yellow]No emails approved. Exiting.[/]")
            return

    if dry_run:
        console.print("[yellow]DRY RUN: No emails were sent.[/]")
        console.print("[dim]Remove --dry-run flag to send.[/]")
        return
    
    # Confirm before sending
    if not typer.confirm(f"\nSend {len(generated)} emails?"):
        console.print("[yellow]Cancelled.[/]")
        return
    
    # Send emails
    try:
        provider = SMTPProvider(sender_name=profile.candidate_name)
        queue = EmailQueue(provider, resume_path=resume)
        
        for recipient, email, r_path in generated:
            queue.add(recipient, email, resume_path=r_path)
        
        console.print(f"\n[bold]Sending {queue.pending_count} emails...[/]")
        stats = await queue.process_all(delay_between=delay)
        
        console.print(f"\n[bold green]✓ Complete![/]")
        console.print(f"  Sent: {stats.sent}")
        console.print(f"  Failed: {stats.failed}")
        
    except Exception as e:
        console.print(f"[red]Send error: {e}[/]")
        raise typer.Exit(1)


@app.command()
def test_smtp():
    """Test SMTP connection and authentication."""
    run_async(_test_smtp())


async def _test_smtp():
    from .sending import SMTPProvider
    
    console.print("[bold]Testing SMTP connection...[/]")
    
    try:
        provider = SMTPProvider()
        success = await provider.test_connection()
        
        if success:
            console.print(f"[green]✓ Connected to {provider.host}:{provider.port}[/]")
            console.print(f"[green]✓ Authenticated as {provider.sender_email}[/]")
        else:
            console.print("[red]✗ Connection failed[/]")
            
    except Exception as e:
        console.print(f"[red]✗ Error: {e}[/]")


@app.command()
def validate_csv(
    csv_file: Path = typer.Argument(..., help="Path to CSV file"),
):
    """Validate CSV file schema and preview records."""
    from .input import CSVProcessor
    
    try:
        processor = CSVProcessor(csv_file)
        is_valid, missing = processor.validate_schema()
        
        if not is_valid:
            console.print(f"[red]✗ Missing columns: {', '.join(missing)}[/]")
            raise typer.Exit(1)
        
        console.print("[green]✓ Schema valid[/]")
        
        records = processor.preview(5)
        
        table = Table(title=f"Preview ({processor.get_record_count()} total)")
        table.add_column("Company")
        table.add_column("HR Name")
        table.add_column("Email")
        table.add_column("Role")
        
        for r in records:
            table.add_row(r.company_name, r.hr_name, r.email, r.job_role)
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
