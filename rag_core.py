"""
RAG engine for the YouTube chatbot.

Pipeline
    1. Ingest     fetch the transcript (with timestamps) from YouTube
    2. Translate  (optional) translate the transcript to English with an LLM
    3. Chunk      semantic chunking: split where the topic changes, keep start/end times
    4. Index      embed the chunks and store them in FAISS
    5. Query      the LLM rewrites the user's question into a better search query
    6. Retrieve   FAISS similarity search, then contextual compression (LLM keeps only
                  the relevant sentences of each chunk)
    7. Answer     the LLM answers ONLY from the retrieved chunks and cites them as [S1], [S2]...
                  Each source maps to a clickable timestamp in the video.

Both app.py (Streamlit) and youtube_chatbot.ipynb import from this file.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

with warnings.catch_warnings():  # langchain-community prints a "being sunset" warning; FAISS still works
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.vectorstores import FAISS

from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)

DEFAULT_CHAT_MODEL = "gpt-5.4-nano"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
    "mr": "Marathi", "gu": "Gujarati", "kn": "Kannada", "ml": "Malayalam", "pa": "Punjabi",
    "ur": "Urdu", "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese",
    "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "ar": "Arabic", "ru": "Russian",
}


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
@dataclass
class Segment:
    """A piece of transcript text with its start and end time in seconds."""
    text: str
    start: float
    end: float


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.split("-")[0], code)


def extract_video_id(url_or_id: str) -> str:
    """Accepts a full YouTube URL (watch, youtu.be, shorts, embed, live) or a bare 11-char ID."""
    s = url_or_id.strip()
    patterns = [
        r"(?:v=|/v/)([A-Za-z0-9_-]{11})",
        r"youtu\.be/([A-Za-z0-9_-]{11})",
        r"/(?:shorts|embed|live)/([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, s)
        if m:
            return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    raise ValueError(f"Could not find a YouTube video ID in: {url_or_id!r}")


def format_timestamp(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def youtube_link(video_id: str, start: float) -> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s"


def make_llm(model: str = DEFAULT_CHAT_MODEL, api_key: str | None = None) -> ChatOpenAI:
    """GPT-5.x / o-series are reasoning models: they take reasoning_effort, not temperature."""
    is_reasoning = model.startswith(("gpt-5", "o1", "o3", "o4"))
    if is_reasoning:
        return ChatOpenAI(model=model, reasoning_effort="low", api_key=api_key)
    return ChatOpenAI(model=model, temperature=0, api_key=api_key)


def make_embeddings(api_key: str | None = None) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL, api_key=api_key)


# ----------------------------------------------------------------------------------------
# Step 1: Ingest
# ----------------------------------------------------------------------------------------
def fetch_transcript(video_id: str, preferred_languages=("en", "hi"), proxy_config=None):
    """
    Returns (snippets, language_code, is_auto_generated).
    snippets = [{'text': ..., 'start': ..., 'duration': ...}, ...]

    Tries the preferred languages first; if none exist, falls back to whatever
    transcript the video has (the app can translate it afterwards).
    proxy_config: optional youtube_transcript_api.proxies config. Needed on cloud hosts
    (Streamlit Cloud, AWS...) because YouTube often blocks their IPs.
    """
    api = YouTubeTranscriptApi(proxy_config=proxy_config)
    transcript_list = api.list(video_id)
    try:
        transcript = transcript_list.find_transcript(list(preferred_languages))
    except NoTranscriptFound:
        available = list(transcript_list)
        if not available:
            raise TranscriptsDisabled(video_id)
        transcript = available[0]
    fetched = transcript.fetch()
    return fetched.to_raw_data(), transcript.language_code, transcript.is_generated


def group_snippets(snippets: list[dict], target_chars: int = 300) -> list[Segment]:
    """
    Caption lines are tiny (3-8 words). Merge consecutive lines into ~sentence-sized
    windows so each one carries enough meaning to embed.
    """
    segments, buf, start = [], [], None
    for snip in snippets:
        text = snip["text"].replace("\n", " ").strip()
        if not text or text.startswith("[") and text.endswith("]"):  # skip [Music], [Applause]
            continue
        if start is None:
            start = snip["start"]
        buf.append(text)
        end = snip["start"] + snip.get("duration", 0)
        if sum(len(t) for t in buf) >= target_chars:
            segments.append(Segment(" ".join(buf), start, end))
            buf, start = [], None
    if buf:
        segments.append(Segment(" ".join(buf), start, end))
    return segments


# ----------------------------------------------------------------------------------------
# Step 2: Translate (optional)
# ----------------------------------------------------------------------------------------
class _Translation(BaseModel):
    lines: list[str] = Field(description="Translated lines, same count and order as the input")


_TRANSLATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You translate YouTube transcript lines into {target}. The transcript may be "
     "auto-generated, so fix obvious recognition errors and add punctuation. "
     "Keep technical terms (e.g. LangChain, RAG, embeddings) in English. "
     "Return exactly {n} lines, one per input line, in the same order."),
    ("human", "{numbered_lines}"),
])


def translate_segments(segments: list[Segment], llm, target: str = "English",
                       batch_size: int = 25, progress=None):
    """Returns (segments, errors). Failed batches keep the original text and report why."""
    chain = _TRANSLATE_PROMPT | llm.with_structured_output(_Translation)
    batches = [segments[i:i + batch_size] for i in range(0, len(segments), batch_size)]
    inputs = [{
        "target": target,
        "n": len(b),
        "numbered_lines": "\n".join(f"{j + 1}. {seg.text}" for j, seg in enumerate(b)),
    } for b in batches]

    results = chain.batch(inputs, config={"max_concurrency": 4}, return_exceptions=True)

    out, errors = [], []
    for i, (batch, res) in enumerate(zip(batches, results)):
        if isinstance(res, Exception):
            errors.append(f"batch {i + 1}: {type(res).__name__}: {res}")
            ok = False
        elif len(res.lines) != len(batch):
            errors.append(f"batch {i + 1}: got {len(res.lines)} lines for {len(batch)} inputs")
            ok = False
        else:
            ok = True
        for j, seg in enumerate(batch):
            text = re.sub(r"^\s*\d+\.\s*", "", res.lines[j]) if ok else seg.text
            out.append(Segment(text, seg.start, seg.end))
        if progress:
            progress((i + 1) / len(batches))
    return out, errors


# ----------------------------------------------------------------------------------------
# Step 3: Semantic chunking (keeps timestamps)
# ----------------------------------------------------------------------------------------
def semantic_chunk(segments: list[Segment], embeddings, breakpoint_percentile: float = 85,
                   buffer: int = 1, min_chars: int = 400, max_chars: int = 2000) -> list[Document]:
    """
    Same idea as LangChain's SemanticChunker, but built on timestamped segments:
      1. embed each segment together with its neighbours (buffer) for context
      2. measure cosine distance between consecutive segments
      3. start a new chunk where the distance is above the given percentile (= topic change)
    Plus size guards: never exceed max_chars, merge chunks smaller than min_chars.
    (SemanticChunker itself splits on . ? ! which auto-captions and Hindi text often lack.)
    """
    if not segments:
        return []
    if len(segments) == 1:
        s = segments[0]
        return [Document(s.text, metadata={"start": s.start, "end": s.end})]

    windows = [
        " ".join(s.text for s in segments[max(0, i - buffer): i + buffer + 1])
        for i in range(len(segments))
    ]
    vecs = np.array(embeddings.embed_documents(windows), dtype=float)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    distances = 1 - np.sum(vecs[:-1] * vecs[1:], axis=1)          # distance between i and i+1
    threshold = np.percentile(distances, breakpoint_percentile)

    groups, current = [], [segments[0]]
    for i in range(1, len(segments)):
        size = sum(len(s.text) for s in current)
        topic_shift = distances[i - 1] > threshold
        too_big = size + len(segments[i].text) > max_chars
        if (topic_shift and size >= min_chars) or too_big:
            groups.append(current)
            current = []
        current.append(segments[i])
    groups.append(current)

    # merge a tiny last chunk into the previous one
    if len(groups) > 1 and sum(len(s.text) for s in groups[-1]) < min_chars / 2:
        groups[-2].extend(groups.pop())

    return [
        Document(
            page_content=" ".join(s.text for s in g),
            metadata={"start": g[0].start, "end": g[-1].end, "chunk": n},
        )
        for n, g in enumerate(groups)
    ]


# ----------------------------------------------------------------------------------------
# Step 4: Index
# ----------------------------------------------------------------------------------------
def build_vector_store(chunks: list[Document], embeddings) -> FAISS:
    return FAISS.from_documents(chunks, embeddings)


# ----------------------------------------------------------------------------------------
# Step 5: Query optimisation
# ----------------------------------------------------------------------------------------
_REWRITE_PROMPT = PromptTemplate.from_template(
    """You improve search queries for a vector database built from a YouTube video transcript
written in {index_language}.

Rewrite the user's question into ONE short, specific search query in {index_language}:
- keep the key terms and names, expand vague words into the concrete topic
- if earlier conversation is given, resolve references like "it" or "that"
- do NOT answer the question; output only the query, nothing else

Earlier conversation (may be empty):
{history}

User question: {question}
Search query:"""
)


def rewrite_query(question: str, llm, index_language: str = "English", history: str = "") -> str:
    chain = _REWRITE_PROMPT | llm | StrOutputParser()
    query = chain.invoke({"question": question, "index_language": index_language,
                          "history": history or "(none)"}).strip().strip('"')
    return query or question


# ----------------------------------------------------------------------------------------
# Step 6: Retrieval + contextual compression
# ----------------------------------------------------------------------------------------
def build_retriever(vector_store: FAISS, llm, k: int = 5, compress: bool = True):
    base = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})
    if not compress:
        return base
    compressor = LLMChainExtractor.from_llm(llm)
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=base)


# ----------------------------------------------------------------------------------------
# Step 7: Answer with citations
# ----------------------------------------------------------------------------------------
_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant answering questions about a YouTube video.\n"
     "Answer ONLY from the transcript sources below. Each source is labelled [S1], [S2]...\n"
     "Rules:\n"
     "- After every claim, cite the source(s) it came from, e.g. [S1] or [S2][S3].\n"
     "- Never cite a source that does not support the claim. Never invent sources.\n"
     "- If the sources do not contain the answer, say you don't know.\n"
     "- Reply in {answer_language}.\n\n"
     "Sources:\n{context}"),
    ("human", "{question}"),
])


def format_sources(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[S{i + 1}] ({format_timestamp(d.metadata['start'])}-{format_timestamp(d.metadata['end'])})\n"
        f"{d.page_content}"
        for i, d in enumerate(docs)
    )


def answer_question(question: str, vector_store: FAISS, llm, *, video_id: str,
                    index_language: str = "English", answer_language: str = "English",
                    k: int = 5, use_rewrite: bool = True, use_compression: bool = True,
                    history: str = "") -> dict:
    """Runs steps 5-7 and returns the answer plus everything needed to show citations."""
    search_query = rewrite_query(question, llm, index_language, history) if use_rewrite else question

    docs = build_retriever(vector_store, llm, k, use_compression).invoke(search_query)
    compressed = use_compression
    if use_compression and not docs:
        # the compressor judged every chunk irrelevant; fall back to plain top-k so the
        # answering step can still decide (it will say "I don't know" if nothing fits)
        docs = vector_store.similarity_search(search_query, k=k)
        compressed = False

    docs = sorted(docs, key=lambda d: d.metadata["start"])  # sources in video order
    chain = _ANSWER_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"question": question, "context": format_sources(docs),
                           "answer_language": answer_language})

    sources = [{
        "label": f"S{i + 1}",
        "start": d.metadata["start"],
        "end": d.metadata["end"],
        "timestamp": format_timestamp(d.metadata["start"]),
        "url": youtube_link(video_id, d.metadata["start"]),
        "text": d.page_content,
    } for i, d in enumerate(docs)]

    return {"answer": answer, "search_query": search_query, "sources": sources,
            "compressed": compressed}


def link_citations(answer: str, sources: list[dict]) -> str:
    """Turns [S2] in the answer into a markdown link that jumps to that moment in the video."""
    by_label = {s["label"]: s for s in sources}

    def repl(m):
        s = by_label.get(m.group(1))
        return f"[[{s['timestamp']}]]({s['url']})" if s else m.group(0)

    return re.sub(r"\[(S\d+)\]", repl, answer)
