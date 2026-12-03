"""Ask questions about an FDA drug label (simple RAG).

Retrieval: label sections are split into overlapping chunks and ranked with
TF-IDF cosine similarity.
Generation (optional): if ANTHROPIC_API_KEY or OPENAI_API_KEY is set, an LLM
writes an answer using ONLY the retrieved chunks. Without a key, the app
shows the most relevant passages instead.
"""
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def chunk_label(label, words_per_chunk=120, overlap=30):
    chunks = []
    step = words_per_chunk - overlap
    for section, text in label.items():
        words = re.sub(r"\s+", " ", text).split(" ")
        for i in range(0, max(len(words) - overlap, 1), step):
            piece = " ".join(words[i:i + words_per_chunk]).strip()
            if piece:
                chunks.append({"section": section.replace("_", " ").title(), "text": piece})
    return chunks


def retrieve(chunks, question, k=4):
    if not chunks:
        return []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform([c["text"] for c in chunks] + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    top = scores.argsort()[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in top if scores[i] > 0]


def _prompt(brand, question, passages):
    context = "\n\n".join(f"[{i + 1}] ({p['section']}) {p['text']}" for i, p in enumerate(passages))
    return (
        f"You answer questions about the FDA label for {brand}. Use ONLY the label "
        f"excerpts below. Cite excerpts like [1]. If the answer is not in them, say so.\n\n"
        f"Excerpts:\n{context}\n\nQuestion: {question}"
    )


def llm_available():
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))


def answer(brand, question, passages):
    """Return an LLM answer, or None if no API key is configured."""
    prompt = _prompt(brand, question, passages)
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    return None
