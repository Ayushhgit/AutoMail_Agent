"""CSV processor with schema validation."""

import csv
from pathlib import Path
from typing import Iterator

from pydantic import ValidationError
from rich.console import Console

from ..models import RecipientRecord

console = Console()


class CSVValidationError(Exception):
    """Raised when CSV validation fails."""
    def __init__(self, errors: list[dict]):
        self.errors = errors
        super().__init__(f"CSV validation failed with {len(errors)} errors")


class CSVProcessor:
    """Processes and validates CSV files with recipient data."""
    
    REQUIRED_COLUMNS = {"company_name", "hr_name", "email", "job_role"}
    OPTIONAL_COLUMNS = {"company_domain"}
    
    # Column name aliases for flexibility
    COLUMN_ALIASES = {
        "company": "company_name",
        "company name": "company_name",
        "recruiter": "hr_name",
        "recruiter name": "hr_name",
        "hr": "hr_name",
        "hr name": "hr_name",
        "email id": "email",
        "email address": "email",
        "role": "job_role",
        "position": "job_role",
        "job role": "job_role",
        "domain": "company_domain",
        "company domain": "company_domain",
        "website": "company_domain",
    }
    
    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        self._validate_file_exists()
        self._headers: list[str] = []
        self._normalized_headers: dict[str, str] = {}
    
    def _validate_file_exists(self):
        if not self.file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.file_path}")
        if not self.file_path.suffix.lower() == ".csv":
            raise ValueError(f"Expected CSV file, got: {self.file_path.suffix}")
    
    def _normalize_header(self, header: str) -> str:
        """Normalize header to standard column name."""
        normalized = header.lower().strip()
        return self.COLUMN_ALIASES.get(normalized, normalized.replace(" ", "_"))
    
    def _read_headers(self) -> list[str]:
        """Read and normalize CSV headers."""
        with open(self.file_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            raw_headers = next(reader)
        
        self._headers = raw_headers
        self._normalized_headers = {
            raw: self._normalize_header(raw) for raw in raw_headers
        }
        return list(self._normalized_headers.values())
    
    def validate_schema(self) -> tuple[bool, list[str]]:
        """
        Validate CSV has required columns.
        
        Returns:
            (is_valid, list of missing columns)
        """
        normalized = set(self._read_headers())
        missing = self.REQUIRED_COLUMNS - normalized
        return len(missing) == 0, list(missing)
    
    def process(self, skip_invalid: bool = False) -> Iterator[RecipientRecord]:
        """
        Process CSV and yield validated recipient records.
        
        Args:
            skip_invalid: If True, skip invalid rows. If False, raise on first error.
            
        Yields:
            RecipientRecord for each valid row
        """
        is_valid, missing = self.validate_schema()
        if not is_valid:
            raise CSVValidationError([{
                "row": 0,
                "error": f"Missing required columns: {', '.join(missing)}"
            }])
        
        errors = []
        
        with open(self.file_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            
            for row_num, row in enumerate(reader, start=2):  # +2 for header and 1-indexing
                # Normalize row keys
                normalized_row = {
                    self._normalize_header(k): v.strip() if v else ""
                    for k, v in row.items()
                }
                
                try:
                    record = RecipientRecord(
                        company_name=normalized_row.get("company_name", ""),
                        hr_name=normalized_row.get("hr_name", ""),
                        email=normalized_row.get("email", ""),
                        job_role=normalized_row.get("job_role", ""),
                        company_domain=normalized_row.get("company_domain"),
                    )
                    yield record
                    
                except ValidationError as e:
                    error_info = {
                        "row": row_num,
                        "data": normalized_row,
                        "errors": e.errors()
                    }
                    
                    if skip_invalid:
                        console.print(f"[yellow]⚠ Row {row_num}: Skipped - {e.errors()[0]['msg']}[/]")
                        errors.append(error_info)
                    else:
                        raise CSVValidationError([error_info])
        
        if errors:
            console.print(f"[yellow]⚠ Skipped {len(errors)} invalid rows[/]")
    
    def get_record_count(self) -> int:
        """Get total number of data rows in CSV."""
        with open(self.file_path, 'r', encoding='utf-8-sig') as f:
            return sum(1 for _ in f) - 1  # Subtract header
    
    def preview(self, n: int = 5) -> list[RecipientRecord]:
        """Preview first N valid records."""
        records = []
        for record in self.process(skip_invalid=True):
            records.append(record)
            if len(records) >= n:
                break
        return records
