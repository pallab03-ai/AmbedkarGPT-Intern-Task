from datetime import datetime
import os
import json
import time
from typing import List, Dict, Any, Optional
import functools
import numpy as np

# Optional plotting libraries
try:
	import matplotlib.pyplot as plt
except Exception:
	plt = None
try:
	import seaborn as sns
except Exception:
	sns = None

# Optional utilities
try:
	from tqdm import tqdm
except Exception:
	tqdm = None

# Colorama for nice CLI output
try:
	from colorama import Fore, Style, init as colorama_init
	try:
		colorama_init(autoreset=True)
	except Exception:
		pass
except Exception:
	Fore = Style = type('', (), {'CYAN':'', 'YELLOW':'', 'GREEN':'', 'RESET_ALL':'', 'BRIGHT':'', 'RED':'', 'MAGENTA':''})()

# LangChain / embeddings (optional; errors raised where required)
try:
	from langchain.chains import RetrievalQA
	from langchain.prompts import PromptTemplate
except Exception:
	RetrievalQA = None
	PromptTemplate = None
try:
	from langchain_community.llms import Ollama
except Exception:
	Ollama = None
try:
	from langchain_community.embeddings import HuggingFaceEmbeddings
except Exception:
	HuggingFaceEmbeddings = None

def generate_evaluation_report(results: dict, output_file: str = "evaluation_report.md", chart_paths: dict = None, config: dict = None) -> None:
	"""
	Generates a formatted markdown evaluation report with metrics, per-question results, charts, timestamp, and config details.
	Saves to file and prints summary to console.

	Args:
		results (dict): Results dictionary from run_evaluation.
		output_file (str): Path to save the markdown report.
		chart_paths (dict): Optional. Dict of chart image paths to embed.
		config (dict): Optional. Configuration details to include.
	"""
	now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
	res = results.get("results", [])
	n = len(res)
	avg_sim = sum(r.get("semantic_similarity", 0) for r in res) / n if n else 0
	avg_kw = sum(r.get("keyword_overlap", 0) for r in res) / n if n else 0
	avg_prec = sum(r.get("retrieval_precision", 0) for r in res) / n if n else 0
	avg_time = sum(r.get("response_time", 0) for r in res) / n if n else 0
	# Start markdown
	md = [f"# AmbedkarGPT Evaluation Report\n", f"_Generated: {now}_\n"]
	if config:
		md.append("## Configuration\n")
		for k, v in config.items():
			md.append(f"- **{k}**: {v}\n")
	md.append("## Overall Metrics\n")
	md.append("| Metric | Value |\n|---|---|\n")
	md.append(f"| Avg. Semantic Similarity | {avg_sim:.2f} |\n")
	md.append(f"| Avg. Keyword Overlap (%) | {avg_kw:.1f} |\n")
	md.append(f"| Avg. Retrieval Precision | {avg_prec:.2f} |\n")
	md.append(f"| Avg. Response Time (s) | {avg_time:.2f} |\n")
	md.append(f"| Total Questions | {n} |\n")
	if chart_paths:
		md.append("\n## Visualizations\n")
		for label, path in chart_paths.items():
			rel_path = os.path.relpath(path, os.path.dirname(output_file))
			md.append(f"![{label}]({rel_path})\n")
	md.append("\n## Per-Question Results\n")
	md.append("| # | Question | Similarity | KW Overlap (%) | Precision | Time (s) |\n|---|---|---|---|---|---|\n")
	for i, r in enumerate(res, 1):
		md.append(f"| {i} | {r.get('question','').replace('|','/')} | {r.get('semantic_similarity',0):.2f} | {r.get('keyword_overlap',0):.1f} | {r.get('retrieval_precision',0):.2f} | {r.get('response_time',0):.2f} |\n")
	with open(output_file, "w", encoding="utf-8") as f:
		f.writelines(md)
	print(f"Evaluation report saved to {output_file}")
def visualize_evaluation_results(results: dict) -> dict:
	"""
	Visualizes evaluation results with bar chart (semantic similarity), pie chart (keyword overlap), and response time histogram.
	Saves charts as PNG files and returns their paths.

	Args:
		results (dict): Results dictionary from run_evaluation.

	Returns:
		dict: Paths to saved visualization PNG files.
	"""
	scores = [r.get("semantic_similarity", 0) for r in results.get("results", [])]
	kw_scores = [r.get("keyword_overlap", 0) for r in results.get("results", [])]
	times = [r.get("response_time", 0) for r in results.get("results", [])]
	out_paths = {}
	# Bar chart: Semantic similarity
	plt.figure(figsize=(10, 4))
	if sns:
		sns.barplot(x=list(range(1, len(scores)+1)), y=scores, palette="Blues_d")
	else:
		plt.bar(list(range(1, len(scores)+1)), scores, color='blue')
	plt.title("Semantic Similarity Scores per Question")
	plt.xlabel("Question #")
	plt.ylabel("Semantic Similarity (0-1)")
	plt.ylim(0, 1)
	path1 = "semantic_similarity_scores.png"
	plt.tight_layout(); plt.savefig(path1); plt.close()
	out_paths["semantic_similarity"] = os.path.abspath(path1)
	# Pie chart: Keyword overlap
	plt.figure(figsize=(6, 6))
	bins = [0, 25, 50, 75, 100]
	labels = ["0-25%", "26-50%", "51-75%", "76-100%"]
	kw_bins = [sum(1 for s in kw_scores if bins[i] < s <= bins[i+1]) for i in range(len(bins)-1)]
	if sns:
		colors = sns.color_palette("pastel")
	else:
		colors = None
	plt.pie(kw_bins, labels=labels, autopct="%1.0f%%", colors=colors)
	plt.title("Keyword Overlap Distribution")
	path2 = "keyword_overlap_pie.png"
	plt.tight_layout(); plt.savefig(path2); plt.close()
	out_paths["keyword_overlap"] = os.path.abspath(path2)
	# Histogram: Response times
	plt.figure(figsize=(8, 4))
	if sns:
		sns.histplot(times, bins=10, kde=True, color="orange")
	else:
		plt.hist(times, bins=10, color='orange')
	plt.title("Response Time Distribution")
	plt.xlabel("Response Time (seconds)")
	plt.ylabel("Frequency")
	path3 = "response_time_hist.png"
	plt.tight_layout(); plt.savefig(path3); plt.close()
	out_paths["response_time"] = os.path.abspath(path3)
	return out_paths
def run_evaluation(qa_chain, evaluation_dataset, embeddings_model) -> dict:
	"""
	Runs evaluation on the QA chain using the evaluation dataset and embeddings model.

	For each question:
	- Generates answer using the QA chain
	- Calculates semantic similarity, keyword overlap, and retrieval precision
	- Tracks response time
	- Handles errors for individual test failures
	- Displays a progress bar
	- Returns a comprehensive results dictionary

	Args:
		qa_chain: The QA chain object for answering questions.
		evaluation_dataset: Path to JSON file or loaded list of evaluation questions.
		embeddings_model: Sentence-transformers or compatible embedding model.

	Returns:
		dict: Results dictionary with metrics for each question.
	"""
	if tqdm is None:
		def _tq(x, **kwargs):
			return x
		_tq_desc = lambda it, **kw: it
		_tq = lambda it, **kw: it
	else:
		_tq = tqdm
	# Load dataset if path is given
	if isinstance(evaluation_dataset, str):
		with open(evaluation_dataset, "r", encoding="utf-8") as f:
			dataset = json.load(f)
	else:
		dataset = evaluation_dataset
	results = []
	iterator = _tq(dataset, desc="Evaluating", ncols=80) if tqdm else dataset
	for entry in iterator:
		qid = entry.get("id")
		question = entry.get("question")
		ground_truth = entry.get("ground_truth")
		expected_keywords = entry.get("expected_keywords", [])
		result = {"id": qid, "question": question}
		try:
			start = time.time()
			qa_result = qa_chain({"query": question})
			response_time = time.time() - start
			answer = qa_result.get("result", "")
			sources = qa_result.get("source_documents", [])
			sim = calculate_semantic_similarity(answer, ground_truth, embeddings_model)
			kw_score = keyword_overlap_score(answer, expected_keywords)
			prec, relevant = calculate_retrieval_precision(question, sources, ground_truth)
			result.update({
				"answer": answer,
				"semantic_similarity": sim,
				"keyword_overlap": kw_score,
				"retrieval_precision": prec,
				"relevant_chunks": relevant,
				"response_time": response_time
			})
		except Exception as e:
			result["error"] = str(e)
		results.append(result)
	return {"results": results, "total": len(results)}
def calculate_retrieval_precision(
	query: str,
	retrieved_docs: list,
	ground_truth: str
) -> tuple[float, list]:
	"""
	Calculates retrieval precision by checking if ground truth content appears in retrieved documents.

	Args:
		query (str): The user query.
		retrieved_docs (list): List of retrieved document objects (with 'page_content').
		ground_truth (str): The reference answer or content to check for relevance.

	Returns:
		tuple[float, list]: Precision score (0-1) and list of relevant chunk indices.
	"""
	if not retrieved_docs:
		return 0.0, []
	relevant = []
	gt = ground_truth.strip().lower()
	for i, doc in enumerate(retrieved_docs):
		content = getattr(doc, 'page_content', str(doc)).strip().lower()
		if gt and gt in content:
			relevant.append(i)
	precision = len(relevant) / len(retrieved_docs) if retrieved_docs else 0.0
	return precision, relevant
def keyword_overlap_score(generated_answer: str, expected_keywords: list) -> float:
	"""
	Calculates the percentage of expected keywords found in the generated answer.

	Converts both the answer and keywords to lowercase, uses set operations for efficiency.

	Args:
		generated_answer (str): The answer generated by the model.
		expected_keywords (list): List of expected keywords (strings).

	Returns:
		float: Percentage of expected keywords found in the answer (0-100).
	"""
	if not expected_keywords:
		return 0.0
	answer_words = set(generated_answer.lower().split())
	keywords = set(kw.lower() for kw in expected_keywords)
	found = keywords & answer_words
	score = (len(found) / len(keywords)) * 100
	return score
def calculate_semantic_similarity(
	generated_answer: str,
	ground_truth: str,
	embeddings_model
) -> float:
	"""
	Calculates the semantic similarity (cosine similarity) between a generated answer and ground truth using sentence-transformers.

	Args:
		generated_answer (str): The answer generated by the model.
		ground_truth (str): The reference answer from the dataset.
		embeddings_model: A sentence-transformers model or compatible embedding model.

	Returns:
		float: Cosine similarity score between 0 and 1.

	Edge Cases:
		- If either string is empty, returns 0.0.
	"""
	if not generated_answer.strip() or not ground_truth.strip():
		return 0.0
	try:
		# Support multiple embedding APIs: prefer embed_documents (LangChain), then embed_query, then encode (sentence-transformers)
		emb1 = emb2 = None
		if hasattr(embeddings_model, "embed_documents"):
			vecs = embeddings_model.embed_documents([generated_answer, ground_truth])
			emb1, emb2 = vecs[0], vecs[1]
		elif hasattr(embeddings_model, "embed_query"):
			emb1 = embeddings_model.embed_query(generated_answer)
			emb2 = embeddings_model.embed_query(ground_truth)
		elif hasattr(embeddings_model, "encode"):
			emb1 = embeddings_model.encode([generated_answer])[0]
			emb2 = embeddings_model.encode([ground_truth])[0]
		else:
			raise AttributeError("Embeddings model has no supported encoding method")

		# Convert to numpy arrays and normalize
		emb1 = np.array(emb1, dtype=float)
		emb2 = np.array(emb2, dtype=float)
		norm1 = np.linalg.norm(emb1) + 1e-8
		norm2 = np.linalg.norm(emb2) + 1e-8
		emb1 = emb1 / norm1
		emb2 = emb2 / norm2
		similarity = float(np.dot(emb1, emb2))
		# Cosine similarity can be in [-1,1]; map to [0,1]
		similarity = (similarity + 1.0) / 2.0
		return max(0.0, min(1.0, similarity))
	except Exception as e:
		print(f"Error calculating semantic similarity: {e}")
		return 0.0
def validate_evaluation_dataset(dataset_path: str = "evaluation_dataset.json") -> Dict[str, Any]:
	"""
	Validates the evaluation dataset JSON file for required fields, content, and consistency.

	Checks:
	- All required fields exist in each entry
	- Questions are not empty
	- ground_truth matches content from speech.txt
	- All expected_keywords appear in ground_truth
	- No duplicate questions
	- Returns a validation report with any issues found
	- Raises ValueError if critical issues are found

	Args:
		dataset_path (str): Path to the evaluation dataset JSON file.

	Returns:
		Dict[str, Any]: Validation report with lists of issues and summary.

	Raises:
		ValueError: If critical issues (missing fields, empty questions, or duplicate questions) are found.
	"""
	required_fields = {"id", "question", "expected_keywords", "ground_truth", "question_type", "difficulty"}
	issues = {"missing_fields": [], "empty_questions": [], "ground_truth_mismatch": [], "keyword_missing": [], "duplicate_questions": []}
	try:
		with open(dataset_path, "r", encoding="utf-8") as f:
			data = json.load(f)
	except Exception as e:
		raise ValueError(f"Failed to load dataset: {e}")
	# Load speech.txt for ground_truth validation
	try:
		with open("speech.txt", "r", encoding="utf-8") as f:
			speech_content = f.read().lower()
	except Exception as e:
		speech_content = ""
		issues["ground_truth_mismatch"].append(f"Could not load speech.txt: {e}")
	seen_questions = set()
	for i, entry in enumerate(data):
		# Check required fields
		missing = required_fields - entry.keys()
		if missing:
			issues["missing_fields"].append({"index": i, "missing": list(missing)})
		# Check empty question
		if not entry.get("question", "").strip():
			issues["empty_questions"].append(i)
		# Check duplicate questions
		q = entry.get("question", "").strip().lower()
		if q in seen_questions:
			issues["duplicate_questions"].append(i)
		else:
			seen_questions.add(q)
		# Check ground_truth in speech.txt
		gt = entry.get("ground_truth", "").strip().lower()
		if speech_content and gt and gt not in speech_content:
			issues["ground_truth_mismatch"].append({"index": i, "ground_truth": entry.get("ground_truth")})
		# Check keywords in ground_truth
		for kw in entry.get("expected_keywords", []):
			if kw.lower() not in gt:
				issues["keyword_missing"].append({"index": i, "keyword": kw, "ground_truth": entry.get("ground_truth")})
	# Prepare summary
	summary = {k: len(v) for k, v in issues.items()}
	report = {"issues": issues, "summary": summary}
	# Raise if critical issues
	if issues["missing_fields"] or issues["empty_questions"] or issues["duplicate_questions"]:
		raise ValueError(f"Critical issues found in evaluation dataset: {summary}")
	return report
def track_response_time(func):
	"""
	Decorator to measure and log the execution time of a function.

	Usage:
		@track_response_time
		def answer_query(...):
			...

	Logs the response time in seconds in a user-friendly format.
	"""
	@functools.wraps(func)
	def wrapper(*args, **kwargs):
		start = time.time()
		result = func(*args, **kwargs)
		elapsed = time.time() - start
		print(f"Response time: {elapsed:.2f} seconds")
		return result
	return wrapper
def display_sources(source_documents):
	"""
	Displays retrieved source document chunks with similarity scores, chunk number, and content preview.
	Uses colorama for formatting and includes separators for clarity.

	Args:
		source_documents (list): List of source document objects (with metadata and optionally similarity score).
	"""
	try:
		from colorama import Fore, Style
	except ImportError:
		Fore = Style = type('', (), {'CYAN':'', 'YELLOW':'', 'GREEN':'', 'RESET_ALL':'', 'BRIGHT':''})()
	if not source_documents:
		print(f"{Fore.RED}No source documents to display.")
		return
	print(f"{Fore.YELLOW}{'-'*40}")
	for i, doc in enumerate(source_documents, 1):
		chunk = getattr(doc, 'page_content', str(doc))
		meta = getattr(doc, 'metadata', {})
		score = meta.get('similarity', meta.get('score', 'N/A'))
		preview = chunk[:100].replace('\n', ' ')
		print(f"{Fore.CYAN}Chunk {i} | Similarity: {Fore.GREEN}{score}")
		print(f"{Fore.YELLOW}{preview}{'...' if len(chunk) > 100 else ''}")
		print(f"{Fore.YELLOW}{'-'*40}")
import sys
import time
def interactive_cli(qa_chain):
	"""
	Provides a colorful command-line interface for interacting with the QA chain.

	- Shows a welcome message and sample questions
	- Loops to accept user questions
	- Displays answers and retrieved source chunks
	- Shows 'quit' command to exit
	- Displays loading animation while processing
	- Color codes: questions (cyan), answers (green), sources (yellow)
	- Handles empty queries and errors
	"""
	# colorama imported at module top; use Fore/Style
	print(f"{Style.BRIGHT}{Fore.CYAN}Welcome to AmbedkarGPT CLI!{Style.RESET_ALL}")
	print(f"{Fore.YELLOW}Sample questions:")
	print(f"{Fore.YELLOW}- What is the main message of the speech?")
	print(f"{Fore.YELLOW}- What does Ambedkar say about the shastras?")
	print(f"{Fore.YELLOW}- How can caste be abolished?{Style.RESET_ALL}")
	print(f"{Fore.CYAN}Type 'quit' to exit.\n")
	while True:
		try:
			question = input(f"{Fore.CYAN}Your question: {Style.RESET_ALL}").strip()
			if question.lower() == 'quit':
				print(f"{Fore.YELLOW}Goodbye!")
				break
			if not question:
				print(f"{Fore.RED}Please enter a non-empty question.")
				continue
			print(f"{Fore.YELLOW}Processing...", end="", flush=True)
			for _ in range(3):
				print(".", end="", flush=True)
				time.sleep(0.4)
			print("")
			result = qa_chain({"query": question})
			answer = result.get("result", "No answer found.")
			sources = result.get("source_documents", [])
			print(f"{Fore.GREEN}Answer: {answer}{Style.RESET_ALL}")
			if sources:
				print(f"{Fore.YELLOW}Source Chunks:")
				for i, doc in enumerate(sources):
					chunk = getattr(doc, 'page_content', str(doc))
					print(f"{Fore.YELLOW}[{i+1}] {chunk[:120]}{'...' if len(chunk) > 120 else ''}")
			else:
				print(f"{Fore.YELLOW}No source documents returned.")
		except KeyboardInterrupt:
			print(f"\n{Fore.YELLOW}Goodbye!")
			break
		except Exception as e:
			print(f"{Fore.RED}Error: {e}")
def create_qa_chain(llm, retriever, return_source_documents: bool = True):
	"""
	Creates a RetrievalQA chain using LangChain, with a custom prompt template instructing the LLM to answer only from provided context.

	Args:
		llm: The initialized LLM object (e.g., Ollama).
		retriever: The configured retriever object.
		return_source_documents (bool): If True, the chain will return source documents with the answer.

	Returns:
		object: The configured RetrievalQA chain.
	"""
	try:
		from langchain.chains import RetrievalQA
		from langchain.prompts import PromptTemplate
	except ImportError:
		raise ImportError("langchain is not installed. Please run: pip install langchain")
	prompt_template = (
		"""
		You are an expert assistant. Answer the user's question using ONLY the provided context.\n
		If the answer is not in the context, say you don't know.\n
		Context:\n{context}\n
		Question: {question}\n
		Answer in a clear, concise manner.
		"""
	)
	prompt = PromptTemplate(
		template=prompt_template,
		input_variables=["context", "question"]
	)
	qa_chain = RetrievalQA.from_chain_type(
		llm=llm,
		retriever=retriever,
		chain_type="stuff",
		return_source_documents=return_source_documents,
		chain_type_kwargs={"prompt": prompt}
	)
	return qa_chain
def initialize_llm(model_name: str = "mistral", temperature: float = 0.7):
	"""
	Initializes an Ollama LLM with the specified model and temperature.

	Tests the connection by sending a simple prompt. Handles errors if Ollama is not running.

	Args:
		model_name (str): Name of the Ollama model to use (default: "mistral").
		temperature (float): Sampling temperature for response creativity (default: 0.7).

	Returns:
		object: The initialized Ollama LLM object.

	Raises:
		RuntimeError: If Ollama is not running or connection fails.
	"""
	try:
		from langchain_community.llms import Ollama
	except ImportError:
		raise ImportError("langchain-community is not installed. Please run: pip install langchain-community")
	try:
		llm = Ollama(model=model_name, temperature=temperature)
		# Test connection
		test_prompt = "Say hello."
		_ = llm.invoke(test_prompt)
		return llm
	except Exception as e:
		raise RuntimeError(f"Failed to initialize Ollama LLM or connect to service: {e}")
from typing import List, Optional
from langchain_community.embeddings import HuggingFaceEmbeddings

class EmbeddingsHandler:
	"""
	Singleton class to handle embedding generation using HuggingFaceEmbeddings (all-MiniLM-L6-v2).

	Ensures the model is loaded only once. Provides a method to create embeddings for a list of texts.
	Handles errors during model loading and embedding generation.
	"""
	_instance: Optional["EmbeddingsHandler"] = None
	_model: Optional[HuggingFaceEmbeddings] = None

	def __new__(cls):
		if cls._instance is None:
			cls._instance = super().__new__(cls)
		return cls._instance

	def __init__(self):
		if self._model is None:
			try:
				self._model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
			except Exception as e:
				raise RuntimeError(f"Failed to load HuggingFaceEmbeddings: {e}")

	def create_embeddings(self, texts: List[str]) -> List[list]:
		"""
		Generates embeddings for a list of texts using the loaded HuggingFaceEmbeddings model.

		Args:
			texts (List[str]): List of input texts to embed.

		Returns:
			List[list]: List of embedding vectors.

		Raises:
			RuntimeError: If embedding generation fails.
		"""
		if not self._model:
			raise RuntimeError("Embedding model is not loaded.")
		try:
			return self._model.embed_documents(texts)
		except Exception as e:
			raise RuntimeError(f"Failed to generate embeddings: {e}")
"""
embeddings_handler.py
Handles embedding operations for documents and queries.
"""

# ...existing code...
