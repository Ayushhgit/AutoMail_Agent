"""Email queue with rate limiting."""

import asyncio
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from collections import deque
from pathlib import Path
import json

from rich.console import Console

from ..config import get_settings
from ..models import GeneratedEmail, RecipientRecord, EmailJob
from .smtp import SMTPProvider, SendResult

console = Console()


@dataclass
class QueueStats:
    """Queue statistics."""
    total: int = 0
    sent: int = 0
    failed: int = 0
    pending: int = 0
    
    sent_this_hour: int = 0
    sent_today: int = 0


class EmailQueue:
    """Email queue with rate limiting and retry logic."""
    
    def __init__(
        self,
        provider: SMTPProvider,
        max_per_hour: int | None = None,
        max_per_day: int | None = None,
        resume_path: Path | str | None = None,
    ):
        settings = get_settings()
        self.provider = provider
        self.max_per_hour = max_per_hour or settings.max_emails_per_hour
        self.max_per_day = max_per_day or settings.max_emails_per_day
        self.resume_path = Path(resume_path) if resume_path else None
        
        self._queue: deque[EmailJob] = deque()
        self._results: list[tuple[EmailJob, SendResult]] = []
        self._paused = False
        self._stopped = False
        
        # Rate limiting tracking
        self._hour_window: list[datetime] = []
        self._day_window: list[datetime] = []
    
    def add(
        self,
        recipient: RecipientRecord,
        email: GeneratedEmail,
        job_id: str | None = None,
        resume_path: Path | str | None = None
    ) -> str:
        """Add email to queue."""
        import uuid
        job_id = job_id or uuid.uuid4().hex[:8]
        
        # Use specific resume path if provided, else default
        final_resume_path = str(resume_path) if resume_path else (str(self.resume_path) if self.resume_path else "")
        
        job = EmailJob(
            id=job_id,
            recipient=recipient,
            email=email,
            resume_path=final_resume_path
        )
        
        self._queue.append(job)
        return job_id
    
    def add_batch(
        self,
        items: list[tuple[RecipientRecord, GeneratedEmail]]
    ) -> list[str]:
        """Add multiple emails to queue."""
        job_ids = []
        for recipient, email in items:
            job_id = self.add(recipient, email)
            job_ids.append(job_id)
        return job_ids
    
    def _can_send(self) -> tuple[bool, str]:
        """Check if we can send based on rate limits."""
        now = datetime.now()
        
        # Clean old entries
        hour_ago = now - timedelta(hours=1)
        day_ago = now - timedelta(days=1)
        
        self._hour_window = [t for t in self._hour_window if t > hour_ago]
        self._day_window = [t for t in self._day_window if t > day_ago]
        
        if len(self._hour_window) >= self.max_per_hour:
            wait_time = (self._hour_window[0] + timedelta(hours=1) - now).seconds
            return False, f"Hourly limit reached. Wait {wait_time}s"
        
        if len(self._day_window) >= self.max_per_day:
            return False, "Daily limit reached"
        
        return True, ""
    
    def _record_send(self):
        """Record a send for rate limiting."""
        now = datetime.now()
        self._hour_window.append(now)
        self._day_window.append(now)
    
    async def process_one(self) -> tuple[EmailJob, SendResult] | None:
        """Process single email from queue."""
        if not self._queue:
            return None
        
        can_send, reason = self._can_send()
        if not can_send:
            console.print(f"[yellow]Rate limited: {reason}[/]")
            return None
        
        job = self._queue.popleft()
        job.status = "sending"
        job.attempts += 1
        
        try:
            result = await self.provider.send(
                job.recipient,
                job.email,
                job.resume_path if job.resume_path else None
            )
            
            if result.success:
                job.status = "sent"
                self._record_send()
            else:
                job.status = "failed"
                job.error = result.error
            
            self._results.append((job, result))
            return job, result
            
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
            result = SendResult(success=False, error=str(e))
            self._results.append((job, result))
            return job, result
    
    async def process_all(
        self,
        delay_between: float = 2.0,
        on_send: callable | None = None
    ) -> QueueStats:
        """
        Process all emails in queue with rate limiting.
        
        Args:
            delay_between: Seconds between sends
            on_send: Callback(job, result) after each send
            
        Returns:
            QueueStats with send statistics
        """
        stats = QueueStats(total=len(self._queue))
        stats.pending = len(self._queue)
        
        while self._queue and not self._stopped:
            if self._paused:
                await asyncio.sleep(1)
                continue
            
            result = await self.process_one()
            
            if result is None:
                # Rate limited, wait and retry
                await asyncio.sleep(30)
                continue
            
            job, send_result = result
            stats.pending = len(self._queue)
            
            if send_result.success:
                stats.sent += 1
                stats.sent_this_hour = len(self._hour_window)
                stats.sent_today = len(self._day_window)
                console.print(f"[green]✓ Sent to {job.recipient.email}[/]")
            else:
                stats.failed += 1
                console.print(f"[red]✗ Failed: {job.recipient.email} - {send_result.error}[/]")
            
            if on_send:
                on_send(job, send_result)
            
            # Delay between sends
            if self._queue:
                await asyncio.sleep(delay_between)
        
        return stats
    
    def pause(self):
        """Pause queue processing."""
        self._paused = True
        console.print("[yellow]Queue paused[/]")
    
    def resume(self):
        """Resume queue processing."""
        self._paused = False
        console.print("[green]Queue resumed[/]")
    
    def stop(self):
        """Stop queue processing."""
        self._stopped = True
        console.print("[red]Queue stopped[/]")
    
    @property
    def pending_count(self) -> int:
        return len(self._queue)
    
    @property
    def results(self) -> list[tuple[EmailJob, SendResult]]:
        return self._results
    
    def get_stats(self) -> QueueStats:
        """Get current queue statistics."""
        stats = QueueStats(
            total=len(self._results) + len(self._queue),
            sent=sum(1 for _, r in self._results if r.success),
            failed=sum(1 for _, r in self._results if not r.success),
            pending=len(self._queue),
            sent_this_hour=len(self._hour_window),
            sent_today=len(self._day_window),
        )
        return stats
