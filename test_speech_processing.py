"""
test_speech_processing.py
Pytest unit tests for speech.txt processing in AmbedkarGPT.
"""

import os
import pytest
from langchain_community.document_loaders import TextLoader
from embeddings_handler import EmbeddingsHandler, split_text, create_vector_store, initialize_llm, create_qa_chain
import config

@pytest.fixture(scope="module")
def speech_file_path():
    return config.TEXT_FILE_PATH

@pytest.fixture(scope="module")
def speech_content(speech_file_path):
    with open(speech_file_path, "r", encoding="utf-8") as f:
        return f.read()

@pytest.fixture(scope="module")
def loaded_document(speech_file_path):
    loader = TextLoader(speech_file_path, encoding="utf-8")
    return loader.load()

@pytest.fixture(scope="module")
def speech_chunks(loaded_document):
    return split_text(loaded_document, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

@pytest.fixture(scope="module")
def embeddings(speech_chunks):
    embedder = EmbeddingsHandler()
    texts = [getattr(chunk, 'page_content', str(chunk)) for chunk in speech_chunks]
    return embedder.create_embeddings(texts)

@pytest.mark.basic
def test_speech_file_exists(speech_file_path):
    assert os.path.isfile(speech_file_path), f"File not found: {speech_file_path}"
    size = os.path.getsize(speech_file_path)
    assert size > 0, "speech.txt is empty!"

@pytest.mark.content
def test_speech_file_content(speech_content):
    for kw in ["shastras", "caste", "remedy"]:
        assert kw in speech_content.lower(), f"Keyword '{kw}' not found in speech.txt"
    words = speech_content.split()
    assert len(words) > 100, f"Word count too low: {len(words)}"
    try:
        speech_content.encode("utf-8")
    except UnicodeEncodeError:
        pytest.fail("speech.txt is not valid UTF-8")

@pytest.mark.loading
def test_speech_loading(loaded_document, speech_content):
    assert loaded_document, "TextLoader failed to load speech.txt"
    doc_text = getattr(loaded_document[0], 'page_content', '')
    assert doc_text.strip() == speech_content.strip(), "Loaded content does not match file content"

@pytest.mark.chunking
def test_speech_chunking(speech_chunks):
    assert speech_chunks, "No chunks created from speech.txt"
    assert 2 <= len(speech_chunks) <= 10, f"Unexpected chunk count: {len(speech_chunks)}"
    for i, chunk in enumerate(speech_chunks):
        content = getattr(chunk, 'page_content', '')
        assert content.strip(), f"Chunk {i} is empty"
    # Check overlap
    if len(speech_chunks) > 1:
        first = getattr(speech_chunks[0], 'page_content', '')
        second = getattr(speech_chunks[1], 'page_content', '')
        overlap = first[-config.CHUNK_OVERLAP:] == second[:config.CHUNK_OVERLAP]
        assert overlap, "Chunk overlap not working as expected"

@pytest.mark.embedding
def test_speech_embedding(speech_chunks, embeddings):
    assert embeddings, "No embeddings generated"
    assert len(embeddings) == len(speech_chunks), "Embedding count does not match chunk count"
    dim = len(embeddings[0])
    assert dim > 0, "Embedding dimension is zero"
    for i, emb in enumerate(embeddings):
        assert any(abs(x) > 1e-6 for x in emb), f"Embedding {i} is a zero vector"

@pytest.mark.vectorstore
def test_vector_store_with_speech(speech_chunks, embeddings):
    vector_store = create_vector_store(speech_chunks, embeddings, config.VECTOR_STORE_PATH)
    assert vector_store is not None, "Failed to create vector store"
    # Query for 'shastras'
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    results = retriever.get_relevant_documents("shastras")
    assert results, "No results returned for query 'shastras'"
    for doc in results:
        meta = getattr(doc, 'metadata', {})
        assert meta.get('source') == 'speech.txt', "Metadata 'source' missing or incorrect"
        assert 'chunk_index' in meta, "Metadata 'chunk_index' missing"

@pytest.mark.qa
def test_qa_on_speech(speech_chunks, embeddings):
    vector_store = create_vector_store(speech_chunks, embeddings, config.VECTOR_STORE_PATH)
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})
    llm = initialize_llm(model_name=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)
    qa_chain = create_qa_chain(llm, retriever)
    question = "What does Ambedkar say about the shastras?"
    result = qa_chain({"query": question})
    answer = result.get("result", "")
    assert answer, "QA chain returned empty answer"
    assert any(kw in answer.lower() for kw in ["shastras", "caste", "remedy"]), "Relevant keyword not found in answer"
    sources = result.get("source_documents", [])
    assert sources, "No source documents returned by QA chain"
