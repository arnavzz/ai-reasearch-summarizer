#!/usr/bin/env python3
"""
Verification script for AI Research Summarizer setup
"""

import sys
import os
import subprocess
import requests
import time

def check_python_version():
    """Check Python version"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 9:
        print(f"[OK] Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"[FAIL] Python {version.major}.{version.minor}.{version.micro} - Need Python 3.9+")
        return False

def check_dependencies():
    """Check if key dependencies can be imported"""
    print("\nChecking dependencies...")
    
    dependencies = [
        'fastapi',
        'uvicorn',
        'pydantic',
        'transformers',
        'sentence_transformers',
        'torch',
        'faiss',
        'fitz',  # PyMuPDF
        'sqlalchemy',
        'pytest'
    ]
    
    all_good = True
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"[OK] {dep}")
        except ImportError:
            print(f"[FAIL] {dep} - Missing")
            all_good = False
    
    return all_good

def check_file_structure():
    """Check if all required files and directories exist"""
    print("\nChecking file structure...")
    
    required_paths = [
        'README.md',
        'LICENSE',
        '.gitignore',
        'app/backend/main.py',
        'app/backend/config.py',
        'app/backend/requirements.txt',
        'app/backend/src/parsing',
        'app/backend/src/chunking',
        'app/backend/src/embeddings',
        'app/backend/src/index',
        'app/backend/src/retrieval',
        'app/backend/src/generator',
        'tests/test_main.py',
        'Dockerfile',
        'docker-compose.yml'
    ]
    
    all_good = True
    for path in required_paths:
        if os.path.exists(path):
            print(f"[OK] {path}")
        else:
            print(f"[FAIL] {path} - Missing")
            all_good = False
    
    return all_good

def test_fastapi_import():
    """Test if FastAPI app can be imported"""
    print("\nTesting FastAPI import...")
    
    try:
        sys.path.append('app/backend')
        from main import app
        print("[OK] FastAPI app import")
        return True
    except Exception as e:
        print(f"[FAIL] FastAPI app import - {e}")
        return False

def run_tests():
    """Run the test suite"""
    print("\nRunning tests...")
    
    try:
        result = subprocess.run([
            sys.executable, '-m', 'pytest', 'tests/', '-v'
        ], capture_output=True, text=True, cwd='.')
        
        if result.returncode == 0:
            print("[OK] Tests - PASSED")
            return True
        else:
            print("[FAIL] Tests - FAILED")
            print(result.stdout)
            print(result.stderr)
            return False
    except Exception as e:
        print(f"[FAIL] Tests - Error: {e}")
        return False

def main():
    """Main verification function"""
    print("AI Research Summarizer - Setup Verification")
    print("=" * 50)
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("File Structure", check_file_structure),
        ("FastAPI Import", test_fastapi_import),
        ("Tests", run_tests)
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"[ERROR] {name} - {e}")
            results.append((name, False))
    
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    all_passed = True
    for name, passed in results:
        status = "[PASS]" if passed else "[FAIL]"
        print(f"{name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("ALL CHECKS PASSED! Setup is ready.")
        print("\nNext steps:")
        print("1. Run: docker-compose up --build")
        print("2. Or run locally: cd app/backend && uvicorn main:app --reload")
        print("3. Visit: http://localhost:8000/docs")
    else:
        print("Some checks failed. Please fix the issues above.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
