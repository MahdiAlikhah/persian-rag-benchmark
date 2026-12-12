"""Citation agent (extractive, no LLM) + LangGraph-style node outline.

Graph shape (nodes as plain functions over a state dict, so it ports
1:1 to LangGraph StateGraph when an LLM node is added):

    retrieve -> grade_evidence -> (enough?) -> compose_cited_answer
                      ^   |
                      |   v (not enough, retries left)
                      +-- rewrite_query

v1 honesty: compose is extractive (top sentences from retrieved docs,
each with [docid] citation). No generation, so no hallucinated claims;
the LLM answer node is a documented extension point, not faked.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

@dataclass
class AgentState:
    question: str
    query: str = ""
    hits: list = field(default_factory=list)      # [(docid, title, text, score)]
    answer: str = ""
    citations: list = field(default_factory=list)
    retries: int = 0

class CitationAgent:
    def __init__(self, retriever_search, docs, tokenizer, min_hits: int = 3, max_retries: int = 1):
        """retriever_search(query_tokens, top_k) -> [(doc_index, score)];
        docs: list of dicts with docid/title/text."""
        self.search, self.docs, self.tok = retriever_search, docs, tokenizer
        self.min_hits, self.max_retries = min_hits, max_retries

    # --- nodes ---
    def retrieve(self, s: AgentState) -> AgentState:
        s.query = s.query or s.question
        s.hits = [(self.docs[i]["docid"], self.docs[i].get("title", ""),
                   self.docs[i].get("text", ""), score)
                  for i, score in self.search(self.tok(s.query), top_k=10)]
        return s

    def grade_evidence(self, s: AgentState) -> bool:
        return len(s.hits) >= self.min_hits

    def rewrite_query(self, s: AgentState) -> AgentState:
        # v1 rewrite: drop question words, keep content tokens.
        stop = {"چیست", "چرا", "چگونه", "کجا", "چه", "آیا", "در", "به", "از", "و", "است"}
        s.query = " ".join(t for t in self.tok(s.question) if t not in stop)
        s.retries += 1
        return s

    def compose_cited_answer(self, s: AgentState) -> AgentState:
        q_tokens = set(self.tok(s.question))
        lines, cites = [], []
        for docid, title, text, _ in s.hits[:3]:
            sentences = re.split(r"(?<=[.!؟])\s+", text)
            best = max(sentences, key=lambda x: len(q_tokens & set(self.tok(x))), default="")
            if best.strip():
                lines.append(f"{best.strip()} [{docid}]")
                cites.append(docid)
        s.answer = "\n".join(lines) if lines else "شواهد کافی در اسناد بازیابی‌شده یافت نشد."
        s.citations = cites
        return s

    def run(self, question: str) -> AgentState:
        s = self.retrieve(AgentState(question=question))
        while not self.grade_evidence(s) and s.retries < self.max_retries:
            s = self.retrieve(self.rewrite_query(s))
        return self.compose_cited_answer(s)
