"""
test_ollama.py
Verifies Ollama installation, Mistral model availability, and basic LLM response before running the full RAG system.

Usage:
    python test_ollama.py
"""

import subprocess
import time
from typing import Optional

try:
    from colorama import Fore, Style, init
except ImportError:
    print("colorama is not installed. Please run: pip install colorama")
    exit(1)

init(autoreset=True)

OLLAMA_INSTALL_HINT = "Ollama not found? Run: curl -fsSL https://ollama.ai/install.sh | sh"
MISTRAL_PULL_HINT = "Mistral not found? Run: ollama pull mistral"
OLLAMA_SERVICE_HINT = "Connection failed? Check if Ollama service is running (ollama serve)"


def check_ollama_installed() -> bool:
    try:
        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"{Fore.GREEN}✓ Ollama installed: {result.stdout.strip()}")
            return True
        else:
            print(f"{Fore.RED}✗ Ollama not found. {OLLAMA_INSTALL_HINT}")
            return False
    except Exception:
        print(f"{Fore.RED}✗ Ollama not found. {OLLAMA_INSTALL_HINT}")
        return False


def check_mistral_available() -> bool:
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        if result.returncode == 0 and "mistral" in result.stdout.lower():
            print(f"{Fore.GREEN}✓ Mistral model available")
            return True
        else:
            print(f"{Fore.RED}✗ Mistral model not found. {MISTRAL_PULL_HINT}")
            return False
    except Exception:
        print(f"{Fore.RED}✗ Mistral model not found. {MISTRAL_PULL_HINT}")
        return False


def test_ollama_prompt() -> Optional[str]:
    try:
        from langchain_community.llms import Ollama
    except ImportError:
        print(f"{Fore.RED}langchain-community is not installed. Please run: pip install langchain-community")
        return None
    try:
        llm = Ollama(model="mistral")
        prompt = "Say hello in one sentence"
        start = time.time()
        response = llm.invoke(prompt)
        elapsed = time.time() - start
        print(f"{Fore.GREEN}✓ Successfully generated response in {elapsed:.2f} seconds:")
        print(f"{Fore.CYAN}{response}")
        return response
    except Exception as e:
        print(f"{Fore.RED}✗ Failed to generate response. {OLLAMA_SERVICE_HINT}\nError: {e}")
        return None


def main():
    print(f"{Style.BRIGHT}{Fore.CYAN}Ollama Setup Test{'-'*30}")
    if not check_ollama_installed():
        return
    if not check_mistral_available():
        return
    test_ollama_prompt()

if __name__ == "__main__":
    main()
