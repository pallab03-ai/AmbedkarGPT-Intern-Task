"""
test_full_pipeline.py
End-to-end pytest tests for AmbedkarGPT pipeline: speech.txt → load → split → embed → store → retrieve → answer.
"""

import os
import shutil
import tempfile
import pytest
import json
from langchain_community.document_loaders import TextLoader
from embeddings_handler import EmbeddingsHandler, split_text, create_vector_store, initialize_llm, create_qa_chain
import config

@pytest.fixture(scope="module")
def temp_chroma_dir():
    temp_dir = tempfile.mkdtemp(prefix="chroma_test_")
    yield temp_dir
    shutil.rmtree(temp_dir)

@pytest.fixture(scope="module")
def speech_content():
    with open(config.TEXT_FILE_PATH, "r", encoding="utf-8") as f:
        return f.read()

@pytest.fixture(scope="module")
def loaded_document():
    loader = TextLoader(config.TEXT_FILE_PATH, encoding="utf-8")
    return loader.load()

@pytest.fixture(scope="module")
def speech_chunks(loaded_document):
    return split_text(loaded_document, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

@pytest.fixture(scope="module")
def embeddings(speech_chunks):
    embedder = EmbeddingsHandler()
    texts = [getattr(chunk, 'page_content', str(chunk)) for chunk in speech_chunks]
    return embedder.create_embeddings(texts)

@pytest.fixture(scope="module")
def vector_store(speech_chunks, embeddings, temp_chroma_dir):
    return create_vector_store(speech_chunks, embeddings, temp_chroma_dir)

@pytest.fixture(scope="module")
def retriever(vector_store):
    return vector_store.as_retriever(search_kwargs={"k": config.TOP_K_RESULTS})

@pytest.fixture(scope="module")
def llm():
    return initialize_llm(model_name=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE)

@pytest.fixture(scope="module")
def qa_chain(llm, retriever):
    return create_qa_chain(llm, retriever)

@pytest.fixture(scope="module")
def evaluation_questions():
    with open("evaluation_dataset.json", "r", encoding="utf-8") as f:
        return json.load(f)

@pytest.mark.end2end
def test_full_pipeline_initialization(speech_content, loaded_document, speech_chunks, embeddings, vector_store, retriever, llm, qa_chain):
    assert speech_content, "Speech content is empty"
    assert loaded_document, "Document not loaded"
    assert speech_chunks, "No chunks created"
    assert embeddings and len(embeddings) == len(speech_chunks), "Embeddings missing or count mismatch"
    assert vector_store is not None, "Vector store not created"
    assert retriever is not None, "Retriever not created"
    assert llm is not None, "LLM not initialized"
    assert qa_chain is not None, "QA chain not created"

@pytest.mark.end2end
def test_question_answering_pipeline(qa_chain, evaluation_questions):
    for q in evaluation_questions:
        question = q.get("question", "")
        result = qa_chain({"query": question})
        answer = result.get("result", "")
        assert answer, f"No answer generated for question: {question}"

@pytest.mark.end2end
def test_source_attribution(qa_chain, evaluation_questions, speech_content):
    for q in evaluation_questions:
        question = q.get("question", "")
        result = qa_chain({"query": question})
        sources = result.get("source_documents", [])
        assert sources, f"No sources returned for question: {question}"
        for doc in sources:
            chunk = getattr(doc, 'page_content', '')
            assert chunk.strip() in speech_content, f"Source chunk not found in speech.txt for question: {question}"

@pytest.mark.end2end
def test_edge_cases(qa_chain):
    # Empty question
    result = qa_chain({"query": ""})
    assert result.get("result", None) is not None, "No result for empty question"
    # Very long question
    long_q = "What is the meaning of life? " * 100
    result = qa_chain({"query": long_q})
    assert result.get("result", None) is not None, "No result for very long question"
    # Out-of-domain question
    ood_q = "What is quantum entanglement?"
    result = qa_chain({"query": ood_q})
    assert result.get("result", None) is not None, "No result for out-of-domain question"
    # Special characters
    special_q = "@#$%^&*()_+{}|:<>?~"
    result = qa_chain({"query": special_q})
    assert result.get("result", None) is not None, "No result for special character question"
