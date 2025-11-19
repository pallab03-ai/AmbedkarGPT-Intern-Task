"""
verify_system.py
Comprehensive system verification for AmbedkarGPT pipeline.
"""

import os
import sys
import importlib
import subprocess
from colorama import Fore, Style, init as colorama_init

colorama_init(autoreset=True)

REQUIRED_FILES = [
    "main.py",
    "embeddings_handler.py",
    "retriever.py",
    "config.py",
    "error_handling.py",
    "requirements.txt",
    "evaluation_dataset.json",
    "speech.txt"
]
REQUIRED_PACKAGES = [
    "langchain",
    "chromadb",
    "sentence_transformers",
    "langchain_community",
    "ollama",
    "colorama",
    "matplotlib",
    "seaborn"
]

success = True

def check_file_exists(path):
    if os.path.isfile(path):
        print(f"{Fore.GREEN}✓ {path} exists")
        return True
    else:
        print(f"{Fore.RED}✗ {path} not found")
        return False

def check_python_file_importable(module_name):
    try:
        importlib.import_module(module_name.replace('.py',''))
        print(f"{Fore.GREEN}✓ {module_name} importable")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ {module_name} import failed: {e}")
        return False

def check_requirements():
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"{Fore.GREEN}✓ {pkg} installed")
        except ImportError:
            print(f"{Fore.RED}✗ {pkg} not installed")
            missing.append(pkg)
    return not missing

def check_ollama():
    try:
        result = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"{Fore.GREEN}✓ Ollama installed: {result.stdout.strip()}")
        else:
            print(f"{Fore.RED}✗ Ollama not found. Run: https://ollama.com/download")
            return False
        # Check Mistral model
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
        if result.returncode == 0 and "mistral" in result.stdout.lower():
            print(f"{Fore.GREEN}✓ Mistral model available")
            return True
        else:
            print(f"{Fore.RED}✗ Mistral model not found. Run: ollama pull mistral")
            return False
    except Exception:
        print(f"{Fore.RED}✗ Ollama not found. Run: https://ollama.com/download")
        return False

def check_speech_load():
    try:
        from embeddings_handler import load_document
        doc = load_document("speech.txt")
        assert doc and getattr(doc[0], 'page_content', '').strip()
        print(f"{Fore.GREEN}✓ speech.txt loaded successfully")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ Failed to load speech.txt: {e}")
        return False

def check_chunking():
    try:
        from embeddings_handler import load_document, split_text
        doc = load_document("speech.txt")
        chunks = split_text(doc, 300, 50)
        assert chunks and all(getattr(c, 'page_content', '').strip() for c in chunks)
        print(f"{Fore.GREEN}✓ Chunks created from speech.txt")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ Chunking failed: {e}")
        return False

def check_embeddings():
    try:
        from embeddings_handler import EmbeddingsHandler, load_document, split_text
        doc = load_document("speech.txt")
        chunks = split_text(doc, 300, 50)
        embedder = EmbeddingsHandler()
        embeddings = embedder.create_embeddings([getattr(c, 'page_content', str(c)) for c in chunks])
        assert embeddings and len(embeddings) == len(chunks)
        print(f"{Fore.GREEN}✓ Embeddings generated")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ Embedding generation failed: {e}")
        return False

def check_vector_store():
    try:
        from embeddings_handler import EmbeddingsHandler, load_document, split_text, create_vector_store
        doc = load_document("speech.txt")
        chunks = split_text(doc, 300, 50)
        embedder = EmbeddingsHandler()
        embeddings = embedder.create_embeddings([getattr(c, 'page_content', str(c)) for c in chunks])
        vs = create_vector_store(chunks, embeddings, "./chroma_db")
        assert vs is not None
        print(f"{Fore.GREEN}✓ ChromaDB vector store created")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ Vector store creation failed: {e}")
        return False

def check_similarity_search():
    try:
        from embeddings_handler import EmbeddingsHandler, load_document, split_text, create_vector_store
        doc = load_document("speech.txt")
        chunks = split_text(doc, 300, 50)
        embedder = EmbeddingsHandler()
        embeddings = embedder.create_embeddings([getattr(c, 'page_content', str(c)) for c in chunks])
        vs = create_vector_store(chunks, embeddings, "./chroma_db")
        retriever = vs.as_retriever(search_kwargs={"k": 2})
        results = retriever.get_relevant_documents("shastras")
        assert results
        print(f"{Fore.GREEN}✓ Similarity search works")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ Similarity search failed: {e}")
        return False

def check_llm_answer():
    try:
        from embeddings_handler import initialize_llm, create_qa_chain, EmbeddingsHandler, load_document, split_text, create_vector_store
        doc = load_document("speech.txt")
        chunks = split_text(doc, 300, 50)
        embedder = EmbeddingsHandler()
        embeddings = embedder.create_embeddings([getattr(c, 'page_content', str(c)) for c in chunks])
        vs = create_vector_store(chunks, embeddings, "./chroma_db")
        retriever = vs.as_retriever(search_kwargs={"k": 2})
        llm = initialize_llm()
        qa_chain = create_qa_chain(llm, retriever)
        result = qa_chain({"query": "What is the real remedy?"})
        assert result.get("result", "")
        print(f"{Fore.GREEN}✓ LLM generates answers")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ LLM answer generation failed: {e}")
        return False

def check_evaluation_dataset():
    try:
        from embeddings_handler import validate_evaluation_dataset
        report = validate_evaluation_dataset("evaluation_dataset.json")
        assert report and not report["issues"]["missing_fields"]
        print(f"{Fore.GREEN}✓ Evaluation dataset is valid")
        return True
    except Exception as e:
        print(f"{Fore.RED}✗ Evaluation dataset invalid: {e}")
        return False

if __name__ == "__main__":
    print(f"{Style.BRIGHT}{Fore.CYAN}AmbedkarGPT System Verification{'-'*30}")
    all_ok = True
    # 1. speech.txt exists and has correct content
    all_ok &= check_file_exists("speech.txt")
    # 2. All required Python files present
    for f in REQUIRED_FILES:
        all_ok &= check_file_exists(f)
    # 3. requirements.txt has all dependencies
    all_ok &= check_requirements()
    # 4. Ollama is installed and Mistral model available
    all_ok &= check_ollama()
    # 5. Can load speech.txt successfully
    all_ok &= check_speech_load()
    # 6. Can create chunks from speech
    all_ok &= check_chunking()
    # 7. Can generate embeddings
    all_ok &= check_embeddings()
    # 8. Can create ChromaDB vector store
    all_ok &= check_vector_store()
    # 9. Can perform similarity search
    all_ok &= check_similarity_search()
    # 10. Can generate answers with LLM
    all_ok &= check_llm_answer()
    # 11. Evaluation dataset is valid
    all_ok &= check_evaluation_dataset()
    print(f"\n{Style.BRIGHT}{Fore.CYAN}Verification {'PASSED' if all_ok else 'FAILED'}{Style.RESET_ALL}")
    sys.exit(0 if all_ok else 1)
