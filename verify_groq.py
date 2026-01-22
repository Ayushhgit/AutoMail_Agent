import sys
import asyncio
import os
from pathlib import Path

sys.path.append(str(Path.cwd()))

async def main():
    try:
        print("Checking environment variables...")
        from src.config import get_settings
        settings = get_settings()
        print(f"Groq API Key present: {'Yes' if settings.groq_api_key else 'No'}")
        
        print("\nTesting Local Embeddings (No API needed)...")
        from src.intelligence.embeddings import ProjectEmbedder
        embedder = ProjectEmbedder()
        emb = await embedder.embed_text("Test string")
        print(f"Embedding generated! Length: {len(emb)}")
        
        print("\nTesting Groq Connection...")
        from src.llm_client import get_llm_client
        client = get_llm_client()
        response = await client.generate("Say 'Hello Groq!'")
        print(f"Groq Response: {response}")
        
    except Exception as e:
        print(f"\n❌ Verification Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
