"""LLM client wrapper for Groq API."""

import json
from typing import Any
from groq import AsyncGroq
from tenacity import retry, stop_after_attempt, wait_exponential

from .config import get_settings


class LLMClient:
    """Async Groq client with structured output support."""
    
    def __init__(self, model: str | None = None, temperature: float | None = None):
        settings = get_settings()
        self.client = AsyncGroq(api_key=settings.groq_api_key)
        self.model = model or settings.llm_model
        self.temperature = temperature if temperature is not None else settings.llm_temperature
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        response_format: dict | None = None,
    ) -> dict | str:
        """
        Generate LLM response.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Override temperature
            response_format: If {"type": "json_object"}, returns parsed JSON
            
        Returns:
            Parsed JSON dict or string response
        """
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
        }
        
        if response_format and response_format.get("type") == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        
        response = await self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        
        if response_format and response_format.get("type") in ("json_object", "json_array"):
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                # Try to extract JSON from response
                if "```json" in content:
                    json_str = content.split("```json")[1].split("```")[0]
                    return json.loads(json_str)
                elif "```" in content:
                    json_str = content.split("```")[1].split("```")[0]
                    return json.loads(json_str)
                raise
        
        return content


# Global client instance
_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Get or create LLM client."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
