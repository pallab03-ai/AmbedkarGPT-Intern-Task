"""
validate_speech.py
Validates the integrity and content of speech.txt for AmbedkarGPT assignment.
"""

import os
import sys
import re
from colorama import Fore, Style, init as colorama_init

colorama_init(autoreset=True)

# Assignment reference text (replace with the exact assignment text)
ASSIGNMENT_TEXT = """
[PASTE THE EXACT ASSIGNMENT TEXT HERE]
"""

REQUIRED_PHRASES = [
    "real remedy",
    "sanctity of the shastras",
    "problem of caste",
    "social reform",
    "like the work of a gardener",
    "real enemy"
]
EXPECTED_SIZE_RANGE = (700, 800)
EXPECTED_WORDS = 150


def validate_speech_file(path="speech.txt"):
    print(f"{Style.BRIGHT}{Fore.CYAN}Validating speech.txt integrity...{Style.RESET_ALL}")
    all_ok = True
    # 1. File exists
    if not os.path.isfile(path):
        print(f"{Fore.RED}✗ File not found: {path}")
        return False
    print(f"{Fore.GREEN}✓ File exists: {path}")
    # 2. File size
    size = os.path.getsize(path)
    if EXPECTED_SIZE_RANGE[0] <= size <= EXPECTED_SIZE_RANGE[1]:
        print(f"{Fore.GREEN}✓ File size: {size} bytes (expected ~{EXPECTED_SIZE_RANGE[0]}-{EXPECTED_SIZE_RANGE[1]})")
    else:
        print(f"{Fore.YELLOW}! File size: {size} bytes (expected ~{EXPECTED_SIZE_RANGE[0]}-{EXPECTED_SIZE_RANGE[1]})")
        all_ok = False
    # 3. Read content
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        print(f"{Fore.RED}✗ Error reading file: {e}")
        return False
    # 4. Required phrases
    for phrase in REQUIRED_PHRASES:
        if phrase.lower() in content.lower():
            print(f"{Fore.GREEN}✓ Contains phrase: '{phrase}'")
        else:
            print(f"{Fore.RED}✗ Missing phrase: '{phrase}'")
            all_ok = False
    # 5. Word count
    words = re.findall(r'\b\w+\b', content)
    if abs(len(words) - EXPECTED_WORDS) <= 10:
        print(f"{Fore.GREEN}✓ Word count: {len(words)} (expected ~{EXPECTED_WORDS})")
    else:
        print(f"{Fore.YELLOW}! Word count: {len(words)} (expected ~{EXPECTED_WORDS})")
        all_ok = False
    # 6. Special characters/encoding
    if re.search(r'[^\w\s.,;:\-\'"!?()]', content):
        print(f"{Fore.YELLOW}! Unexpected special characters found")
        all_ok = False
    else:
        print(f"{Fore.GREEN}✓ No unexpected special characters")
    try:
        content.encode("utf-8")
        print(f"{Fore.GREEN}✓ UTF-8 encoding valid")
    except UnicodeEncodeError:
        print(f"{Fore.RED}✗ Encoding issue detected")
        all_ok = False
    # 7. Exact match
    assignment_clean = re.sub(r'\s+', ' ', ASSIGNMENT_TEXT.strip()).strip()
    content_clean = re.sub(r'\s+', ' ', content.strip()).strip()
    if assignment_clean == content_clean:
        print(f"{Fore.GREEN}✓ Content exactly matches assignment text")
    else:
        print(f"{Fore.YELLOW}! Content does not exactly match assignment text")
        all_ok = False
        # Suggest correction
        print(f"{Fore.CYAN}Suggestion: Replace speech.txt content with the provided assignment text.")
    print(f"\n{Style.BRIGHT}{Fore.CYAN}Validation {'PASSED' if all_ok else 'COMPLETED WITH WARNINGS'}{Style.RESET_ALL}")
    return all_ok

if __name__ == "__main__":
    result = validate_speech_file()
    sys.exit(0 if result else 1)
