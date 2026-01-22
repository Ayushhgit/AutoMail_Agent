import asyncio
import sys
from pathlib import Path
import shutil

sys.path.append(str(Path.cwd()))

async def main():
    try:
        # 1. Setup verify dir
        test_dir = Path("verify_resumes")
        if test_dir.exists():
            shutil.rmtree(test_dir)
        test_dir.mkdir()
        
        # 2. Create dummy resumes
        ai_resume = test_dir / "AI_CV.txt"
        ai_resume.write_text("""
        John Doe - AI Researcher
        Experienced in Machine Learning, Deep Learning, PyTorch, TensorFlow.
        Built Large Language Models and Computer Vision systems.
        Research in Transformers and Reinforcement Learning.
        """)
        
        web_resume = test_dir / "Web_CV.txt"
        web_resume.write_text("""
        John Doe - Full Stack Developer
        Expert in React, Node.js, TypeScript, Next.js.
        Built scalable web applications and REST APIs.
        Frontend architecture and database optimization (PostgreSQL).
        """)
        
        print("Created dummy resumes.")
        
        # 3. Test Selector
        from src.intelligence.resume_selector import ResumeSelector
        
        selector = ResumeSelector(test_dir)
        await selector.load_resumes()
        
        print("\nTesting Selection:")
        
        # Case A: AI Role
        match_ai = await selector.select_best_match("Machine Learning Engineer", "OpenAI")
        print(f"Role 'ML Engineer' -> Selected: {match_ai.name}")
        if match_ai.name != "AI_CV.txt":
            print("❌ Expected AI_CV.txt")
            sys.exit(1)
            
        # Case B: Web Role
        match_web = await selector.select_best_match("Frontend Developer", "Vercel")
        print(f"Role 'Frontend Dev' -> Selected: {match_web.name}")
        if match_web.name != "Web_CV.txt":
            print("❌ Expected Web_CV.txt")
            sys.exit(1)
            
        print("\n✅ Verification Successful!")
        
        # Cleanup
        shutil.rmtree(test_dir)
        
    except Exception as e:
        print(f"\n❌ Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
