"""
conversation_history.py
Manages conversation history for AmbedkarGPT sessions.
Features:
- Store Q&A with context, sources, timestamp, similarity/confidence
- Display formatted/colorized history
- Save/load JSON sessions
- Export markdown report
- Analyze most asked topics
"""

import json
import os
import uuid
from datetime import datetime
from collections import Counter
from colorama import Fore, Style, init as colorama_init

colorama_init(autoreset=True)

class ConversationHistory:
    def __init__(self, speech_file="speech.txt", session_id=None):
        self.session_id = session_id or str(uuid.uuid4())
        self.speech_file = speech_file
        self.conversations = []

    def add_entry(self, question, answer, sources, confidence, similarity_scores=None):
        """
        Add a Q&A entry to the conversation history.
        Args:
            question (str): User question.
            answer (str): Model answer.
            sources (list): List of referenced speech.txt chunks (strings or dicts).
            confidence (float): Confidence or similarity score.
            similarity_scores (dict, optional): Additional similarity metrics.
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
        }
        if similarity_scores:
            entry["similarity_scores"] = similarity_scores
        self.conversations.append(entry)

    def display(self):
        """
        Display formatted conversation history with color coding and repeated question highlighting.
        """
        seen_questions = set()
        print(f"{Style.BRIGHT}{Fore.CYAN}Conversation History (Session: {self.session_id}){Style.RESET_ALL}")
        for i, entry in enumerate(self.conversations, 1):
            q = entry["question"]
            a = entry["answer"]
            sources = entry["sources"]
            conf = entry["confidence"]
            repeated = q in seen_questions
            seen_questions.add(q)
            q_color = Fore.YELLOW + (Style.BRIGHT if repeated else "")
            a_color = Fore.GREEN
            print(f"{q_color}Q{i}: {q}{Style.RESET_ALL}")
            print(f"{a_color}A{i}: {a}{Style.RESET_ALL}")
            print(f"{Fore.MAGENTA}Sources: {sources}{Style.RESET_ALL}")
            print(f"{Fore.CYAN}Confidence: {conf:.2f}{Style.RESET_ALL}")
            if repeated:
                print(f"{Fore.RED}[Repeated Question]{Style.RESET_ALL}")
            print("-"*50)

    def save_json(self, path=None):
        """
        Save conversation history to a JSON file.
        Args:
            path (str, optional): Path to save. Defaults to session_id.json.
        """
        data = {
            "session_id": self.session_id,
            "speech_file": self.speech_file,
            "conversations": self.conversations
        }
        path = path or f"{self.session_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"History saved to {path}")

    @classmethod
    def load_json(cls, path):
        """
        Load a previous conversation session from JSON.
        Args:
            path (str): Path to JSON file.
        Returns:
            ConversationHistory
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls(speech_file=data.get("speech_file", "speech.txt"), session_id=data.get("session_id"))
        obj.conversations = data.get("conversations", [])
        return obj

    def export_markdown(self, path=None):
        """
        Export conversation history as a markdown report.
        Args:
            path (str, optional): Path to save. Defaults to session_id.md.
        """
        md = [f"# Conversation History (Session: {self.session_id})\n"]
        for i, entry in enumerate(self.conversations, 1):
            md.append(f"## Q{i}: {entry['question']}")
            md.append(f"**A{i}:** {entry['answer']}")
            md.append(f"- **Sources:** {entry['sources']}")
            md.append(f"- **Confidence:** {entry['confidence']:.2f}")
            if "similarity_scores" in entry:
                md.append(f"- **Similarity Scores:** {entry['similarity_scores']}")
            md.append(f"- **Timestamp:** {entry['timestamp']}")
            md.append("")
        path = path or f"{self.session_id}.md"
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        print(f"Markdown report saved to {path}")

    def analyze_topics(self, top_n=5):
        """
        Analyze most asked topics (keywords) from questions.
        Args:
            top_n (int): Number of top topics to show.
        Returns:
            list: Most common keywords/topics.
        """
        all_words = []
        for entry in self.conversations:
            all_words.extend(entry["question"].lower().split())
        counter = Counter(all_words)
        common = counter.most_common(top_n)
        print(f"Most asked topics: {common}")
        return common

# Example usage:
# hist = ConversationHistory()
# hist.add_entry("What is the remedy?", "The real remedy is...", ["chunk_1"], 0.87)
# hist.display()
# hist.save_json()
# hist2 = ConversationHistory.load_json("<session_id>.json")
# hist2.export_markdown()
# hist2.analyze_topics()
