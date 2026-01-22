"""SMTP email provider with attachment support."""

import asyncio
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from pathlib import Path
from dataclasses import dataclass

import aiosmtplib
from tenacity import retry, stop_after_attempt, wait_exponential

from ..config import get_settings
from ..models import GeneratedEmail, RecipientRecord


@dataclass
class SendResult:
    """Result of email send attempt."""
    success: bool
    message_id: str | None = None
    error: str | None = None


class SMTPProvider:
    """Async SMTP email provider."""
    
    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        username: str | None = None,
        password: str | None = None,
        sender_name: str = "Job Applicant",
    ):
        settings = get_settings()
        self.host = host or settings.smtp_host
        self.port = port or settings.smtp_port
        self.username = username or settings.smtp_username
        self.password = password or settings.smtp_password
        self.sender_name = sender_name
        
        if not self.username or not self.password:
            raise ValueError("SMTP credentials not configured. Set SMTP_USERNAME and SMTP_PASSWORD.")
    
    @property
    def sender_email(self) -> str:
        return self.username
    
    def _create_message(
        self,
        recipient: RecipientRecord,
        email: GeneratedEmail,
        resume_path: Path | None = None
    ) -> MIMEMultipart:
        """Create MIME message with optional attachment."""
        msg = MIMEMultipart()
        msg["From"] = f"{self.sender_name} <{self.sender_email}>"
        msg["To"] = recipient.email
        msg["Subject"] = email.subject
        
        # Email body
        msg.attach(MIMEText(email.body, "plain", "utf-8"))
        
        # Resume attachment
        if resume_path and resume_path.exists():
            with open(resume_path, "rb") as f:
                attachment = MIMEBase("application", "octet-stream")
                attachment.set_payload(f.read())
            
            encoders.encode_base64(attachment)
            
            filename = resume_path.name
            attachment.add_header(
                "Content-Disposition",
                f"attachment; filename={filename}"
            )
            msg.attach(attachment)
        
        return msg
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def send(
        self,
        recipient: RecipientRecord,
        email: GeneratedEmail,
        resume_path: Path | str | None = None
    ) -> SendResult:
        """
        Send email via SMTP.
        
        Args:
            recipient: Target recipient
            email: Generated email content
            resume_path: Optional path to resume file to attach
            
        Returns:
            SendResult with success status
        """
        if resume_path:
            resume_path = Path(resume_path)
        
        msg = self._create_message(recipient, email, resume_path)
        
        try:
            async with aiosmtplib.SMTP(
                hostname=self.host,
                port=self.port,
                start_tls=True,
            ) as smtp:
                await smtp.login(self.username, self.password)
                response = await smtp.send_message(msg)
                
                # Extract message ID from response if available
                message_id = msg.get("Message-ID", f"sent_{recipient.email}")
                
                return SendResult(
                    success=True,
                    message_id=message_id
                )
                
        except aiosmtplib.SMTPAuthenticationError as e:
            return SendResult(
                success=False,
                error=f"Authentication failed: {e}"
            )
        except aiosmtplib.SMTPRecipientsRefused as e:
            return SendResult(
                success=False,
                error=f"Recipient refused: {recipient.email}"
            )
        except Exception as e:
            return SendResult(
                success=False,
                error=str(e)
            )
    
    async def test_connection(self) -> bool:
        """Test SMTP connection and authentication."""
        try:
            async with aiosmtplib.SMTP(
                hostname=self.host,
                port=self.port,
                start_tls=True,
            ) as smtp:
                await smtp.login(self.username, self.password)
                return True
        except Exception:
            return False
