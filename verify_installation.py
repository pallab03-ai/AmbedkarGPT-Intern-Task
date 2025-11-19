"""
verify_installation.py
Checks Python version, verifies installation and import of all required packages, checks Ollama installation, and displays a summary report with colorama feedback.
"""

import sys
import importlib
import subprocess
from typing import List, Tuple

try:
    from colorama import Fore, Style, init
except ImportError:
    print("colorama is not installed. Please run: pip install colorama")
    sys.exit(1)

init(autoreset=True)

REQUIRED_PYTHON = (3, 8)
REQUIREMENTS = [
    ("langchain", "0.1.16"),
    ("chromadb", "0.4.24"),
    ("sentence_transformers", "2.6.1"),
    ("langchain_community", "0.0.29"),
    ("ollama", "0.1.4"),
    ("colorama", "0.4.6"),
    ("matplotlib", "3.8.4"),
    ("seaborn", "0.13.2"),
]


def check_python_version() -> bool:
    version_ok = sys.version_info >= REQUIRED_PYTHON
    version_str = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if version_ok:
        print(f"{Fore.GREEN}✓ Python version: {version_str}")
    else:
        print(f"{Fore.RED}✗ Python version: {version_str} (Requires >= 3.8)")
    return version_ok


def check_package(pkg: str, expected_version: str) -> Tuple[bool, str]:
    try:
        module = importlib.import_module(pkg)
        version = getattr(module, "__version__", None)
        if version and version != expected_version:
            return False, f"Installed version: {version}, Expected: {expected_version}"
        return True, version or "?"
    except ImportError:
        return False, "Not installed"
    except Exception as e:
        return False, str(e)


def check_ollama() -> bool:
    try:
        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"{Fore.GREEN}✓ Ollama installed: {result.stdout.strip()}")
            return True
        else:
            print(f"{Fore.RED}✗ Ollama not found. Run: https://ollama.com/download")
            return False
    except Exception:
        print(f"{Fore.RED}✗ Ollama not found. Run: https://ollama.com/download")
        return False


def main():
    print(f"{Style.BRIGHT}{Fore.CYAN}\nAmbedkarGPT Dependency Verification\n{'-'*40}")
    all_ok = True

    # 1. Python version
    if not check_python_version():
        all_ok = False

    # 2. Package checks
    for pkg, ver in REQUIREMENTS:
        ok, info = check_package(pkg, ver)
        if ok:
            print(f"{Fore.GREEN}✓ {pkg} ({ver})")
        else:
            print(f"{Fore.RED}✗ {pkg} ({ver}) - {info}")
            print(f"  {Fore.YELLOW}Run: pip install {pkg}{'==' + ver if ver else ''}")
            all_ok = False

    # 4. Ollama check
    if not check_ollama():
        all_ok = False

    # 7. Summary
    print(f"\n{Style.BRIGHT}{Fore.CYAN}Summary{'-'*32}")
    if all_ok:
        print(f"{Fore.GREEN}All dependencies are properly installed!")
    else:
        print(f"{Fore.RED}Some dependencies are missing or incorrect. Please fix the issues above.")

if __name__ == "__main__":
    main()
