from typing import List, Any
import os
import sqlite3
import chromadb
try:
	from chromadb.config import Settings
except Exception:
	Settings = None

# Optional LangChain components — import at module load so we fail fast if missing
try:
	from langchain_community.vectorstores import Chroma
	from langchain_community.embeddings import HuggingFaceEmbeddings
except Exception:
	Chroma = None
	HuggingFaceEmbeddings = None

# Colorama for CLI formatting (optional)
try:
	from colorama import Fore, Style
except Exception:
	Fore = Style = type('', (), {'CYAN':'', 'YELLOW':'', 'GREEN':'', 'RESET_ALL':'', 'BRIGHT':'', 'RED':''})()

def setup_retriever(vector_store, k: int = 3, use_mmr: bool = False):
	"""
	Sets up a retriever from the given vector store, configured for top-k similarity or MMR search.

	Args:
		vector_store: The ChromaDB collection or vector store object.
		k (int): Number of top results to return. Defaults to 3.
		use_mmr (bool): If True, use Maximal Marginal Relevance (MMR) search. Defaults to False.

	Returns:
		object: Configured retriever object.
	"""
	if not vector_store:
		raise ValueError("No vector store provided for retriever setup.")
	if not Chroma or not HuggingFaceEmbeddings:
		print(f"{Fore.RED}LangChain Chroma components not available. Install 'langchain-community' to enable retriever setup.{Fore.RESET}")
		return None
	try:
		embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
		retriever = Chroma(
			client=vector_store._client,
			collection_name=vector_store.name,
			embedding_function=embedding_function
		).as_retriever(
			search_type="mmr" if use_mmr else "similarity",
			search_kwargs={"k": k}
		)
		return retriever
	except Exception as e:
		print(f"Error setting up retriever: {e}")
		return None
def inspect_vector_store(vector_store) -> dict:
	"""
	Inspects a ChromaDB vector store: shows document count, sample embeddings, metadata, collection name, and persistence path.
	Uses color formatting for readability and returns an inspection report dictionary.

	Args:
		vector_store: The ChromaDB collection object.

	Returns:
		dict: Inspection report with key statistics and samples.
	"""
	# Fore/Style are provided at module level fallbacks above
	report = {}
	if not vector_store:
		print(f"{Fore.RED}No vector store provided.")
		return report
	try:
		# Get collection name and path
		collection_name = getattr(vector_store, 'name', 'unknown')
		# Robustly obtain the persistence path. Some Chroma client implementations
		# store settings as a dict (with .get) while others expose a Settings
		# object without .get. Try both attribute and dict access, and fall
		# back to common client attributes.
		client_obj = getattr(vector_store, '_client', None)
		settings_obj = getattr(client_obj, '_settings', None)
		persist_path = 'unknown'
		try:
			if isinstance(settings_obj, dict):
				persist_path = settings_obj.get('persist_directory', 'unknown')
			else:
				# Check a few likely attribute names on Settings or client
				persist_path = (
					getattr(settings_obj, 'persist_directory', None)
					or getattr(settings_obj, 'persist_path', None)
					or getattr(settings_obj, 'path', None)
					or getattr(client_obj, 'path', None)
					or getattr(client_obj, '_path', None)
					or 'unknown'
				)
		except Exception:
			persist_path = 'unknown'
		# Get all ids
		ids = vector_store.get(ids=None)["ids"]
		total_docs = len(ids)
		print(f"{Style.BRIGHT}{Fore.CYAN}Vector Store Inspection{Style.RESET_ALL}")
		print(f"{Fore.YELLOW}Collection: {Fore.GREEN}{collection_name}")
		print(f"{Fore.YELLOW}Persistence Path: {Fore.GREEN}{persist_path}")
		print(f"{Fore.YELLOW}Total Documents: {Fore.GREEN}{total_docs}")
		# Sample documents
		sample = None
		try:
			sample = vector_store.get(ids=ids[:3])
		except Exception:
			sample = None
		print(f"{Fore.YELLOW}Sample Embeddings and Metadata:")
		if sample and isinstance(sample, dict) and sample.get('ids'):
			for i in range(len(sample.get("ids", []))):
				try:
					print(f"{Fore.CYAN}ID: {Fore.WHITE}{sample['ids'][i]}")
					print(f"{Fore.CYAN}Metadata: {Fore.WHITE}{sample['metadatas'][i]}")
					emb = sample.get('embeddings')
					if emb and len(emb) > i and isinstance(emb[i], (list, tuple)):
						print(f"{Fore.CYAN}Embedding (first 5): {Fore.WHITE}{emb[i][:5]}")
				except Exception:
					# Skip problematic sample entries
					continue
		else:
			print(f"{Fore.RED}No sample embeddings available or unexpected data format.")
		# Verify all chunks stored
		all_stored = total_docs > 0 and all(isinstance(id, str) for id in ids)
		print(f"{Fore.YELLOW}All speech.txt chunks stored: {Fore.GREEN if all_stored else Fore.RED}{all_stored}")
		# Safely build report fields, guarding against None or unexpected formats
		sample_ids = sample.get("ids", []) if isinstance(sample, dict) and sample.get("ids") else []
		sample_metadatas = sample.get("metadatas", []) if isinstance(sample, dict) and sample.get("metadatas") else []
		embeddings_list = sample.get("embeddings") if isinstance(sample, dict) and sample.get("embeddings") else []
		sample_embeddings = [emb[:5] for emb in embeddings_list] if embeddings_list else []
		report = {
			"collection_name": collection_name,
			"persist_path": persist_path,
			"total_documents": total_docs,
			"sample_ids": sample_ids,
			"sample_metadatas": sample_metadatas,
			"sample_embeddings": sample_embeddings,
			"all_stored": all_stored
		}
		return report
	except Exception as e:
		print(f"{Fore.RED}Error inspecting vector store: {e}")
		return report


def create_vector_store(
	text_chunks: List[Any],
	embeddings: Any,
	persist_directory: str = "./chroma_db"
) -> Any:
	"""
	Creates a ChromaDB vector store from text chunks and embeddings, with metadata and local persistence.

	- Sets collection name to "ambedkar_speech".
	- Adds metadata to each chunk: source, chunk_index, chunk_length, doc_type.
	- Persists the database locally at persist_directory.
	- Checks if collection exists: prompts user to recreate or load existing.
	- Logs number of chunks embedded.
	- Returns the vector store object.
	- Handles errors and logs issues.

	Args:
		text_chunks (List[Any]): List of chunked Document objects.
		embeddings (Any): Embedding model or vectors.
		persist_directory (str): Directory to persist ChromaDB database.

	Returns:
		Any: The ChromaDB vector store object.
	"""
	collection_name = "ambedkar_speech"
	def _ensure_topic_column(path):
		db_file = os.path.join(path, "chroma.sqlite3")
		if not os.path.exists(db_file):
			return False
		try:
			with sqlite3.connect(db_file) as conn:
				for table in ['collections', 'segments']:
					try:
						conn.execute(f"ALTER TABLE {table} ADD COLUMN topic TEXT")
					except sqlite3.OperationalError:
						pass  # Column might already exist
				conn.commit()
			return True
		except sqlite3.OperationalError:
			return False
	try:
		if not os.path.exists(persist_directory):
			os.makedirs(persist_directory)
		attempt = 0
		client = None
		while attempt < 2:
			try:
				client = chromadb.PersistentClient(path=persist_directory, settings=Settings(allow_reset=True))
				collections = [c.name for c in client.list_collections()]
				break
			except sqlite3.OperationalError as exc:
				if "topic" in str(exc) and attempt == 0:
					print("Detected incompatible Chroma schema; adding missing column...")
					_ensure_topic_column(persist_directory)
					attempt += 1
					continue
				else:
					raise
		if collection_name in collections:
			resp = input(f"Collection '{collection_name}' exists. Type 'recreate' to delete and start fresh, or 'load' to use existing: ").strip().lower()
			if resp == 'recreate':
				client.delete_collection(collection_name)
				print(f"Deleted existing collection '{collection_name}'. Creating new one...")
				collection = client.create_collection(collection_name)
			elif resp == 'load':
				print(f"Loading existing collection '{collection_name}'.")
				collection = client.get_collection(collection_name)
				return collection
			else:
				raise ValueError("Invalid input. Aborting vector store creation.")
		else:
			collection = client.create_collection(collection_name)
		# Prepare documents and metadata
		documents = [getattr(chunk, 'page_content', str(chunk)) for chunk in text_chunks]
		metadatas = [
			{
				"source": "speech.txt",
				"chunk_index": i,
				"chunk_length": len(documents[i]),
				"doc_type": "ambedkar_annihilation_of_caste"
			}
			for i in range(len(documents))
		]
		# Generate embeddings if needed
		if callable(getattr(embeddings, 'embed_documents', None)):
			vectors = embeddings.embed_documents(documents)
		else:
			vectors = embeddings
		# Add to collection
		ids = [f"speech_{i}" for i in range(len(documents))]
		collection.add(
			documents=documents,
			metadatas=metadatas,
			embeddings=vectors,
			ids=ids
		)
		print(f"Embedded and stored {len(documents)} chunks in collection '{collection_name}'.")
		persist_fn = getattr(client, "persist", None)
		if callable(persist_fn):
			persist_fn()
			print(f"ChromaDB persisted at '{persist_directory}'.")
		return collection
	except Exception as e:
		print(f"Error creating vector store: {e}")
		return None
"""
retriever.py
Manages vector store operations for retrieval in the RAG-based Q&A system.
"""

# ...existing code...
