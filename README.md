# 🎬 YouTube Video Chatbot (RAG)

Chat with any YouTube video. Paste a link, ask questions, and get answers **grounded in the video's transcript**, with **clickable timestamp citations** that jump to the exact moment in the video.

Works with **Hindi and other non-English videos**: the transcript is translated to English before indexing, and answers can be given in English or Hindi.

**Live demo:** _add your Streamlit link here_

---

## What it does

1. Paste a YouTube link and click **Process video**.
2. The app fetches the transcript, translates it if needed, splits it into topic-based chunks and indexes them in FAISS.
3. Ask anything: *"Summarise this video"*, *"Is Brighton discussed?"*, *"What did he say about the midfield?"*
4. Every answer cites its sources as links like **[12:47]**. Click one to open the video at that second.

## Features

| Stage | Technique |
|---|---|
| **Ingestion** | `youtube-transcript-api`; keeps the start time of every caption line and falls back to any available language |
| **Translation** | LLM translation with structured output (Pydantic), so every line keeps its timestamp; also cleans noisy auto-captions. Failed batches are reported, not hidden |
| **Chunking** | **Semantic chunking**: embeds consecutive segments and starts a new chunk where cosine distance spikes (a topic change) |
| **Vector store** | **FAISS** with OpenAI `text-embedding-3-small` |
| **Query optimisation** | The LLM rewrites vague or follow-up questions into a specific search query, using recent chat history |
| **Retrieval** | FAISS similarity search + **contextual compression** (`LLMChainExtractor` keeps only the relevant sentences of each chunk) |
| **Generation** | Answers only from the retrieved sources, cites them as `[S1]`, `[S2]`, and says "I don't know" when the video doesn't cover the question |
| **UI** | Streamlit chat with an embedded video player, a chunk browser, settings toggles and a "How this answer was found" panel |

## Architecture

```
YouTube link ─► transcript (with timestamps) ─► [LLM translation → English] ─► semantic chunks
                                                                                   │
                                                                          embed + FAISS index
                                                                                   │
question ─► LLM query rewrite ─► FAISS top-k ─► contextual compression ─► LLM answer with [S1] citations
                                                                                   │
                                                                   [S1] → clickable [12:47] timestamp link
```

## Project structure

```
app.py                     Streamlit app (UI)
rag_core.py                The RAG pipeline: ingestion, translation, chunking, indexing, retrieval, answering
youtube_rag_chatbot.ipynb  Step-by-step notebook: every stage explained and run cell by cell,
                           plus the same pipeline written as LangChain LCEL chains
requirements.txt           Dependencies
```

## Run locally

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```
OPENAI_API_KEY=sk-...
```

Start the app:

```bash
python -m streamlit run app.py
```

It opens at `http://localhost:8501`. You can also launch it from the last cell of the notebook.

## Deploy on Streamlit Community Cloud

1. Push the repo to GitHub. `.env` is excluded by `.gitignore`; never commit your API key.
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick this repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.11 and add this secret:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ```
4. Click **Deploy**.

**Note:** YouTube often blocks transcript requests from cloud servers. If the deployed app reports "YouTube blocked the transcript request", run it locally, or add a residential proxy to the secrets (`WEBSHARE_PROXY_USERNAME` / `WEBSHARE_PROXY_PASSWORD`, or `PROXY_URL`).

## Settings in the app

| Setting | Effect |
|---|---|
| Chat model | `gpt-5.4-nano` (default, cheapest; reasoning effort set to low), `gpt-4o-mini` (no reasoning tokens), `gpt-5.4-mini` |
| Translate transcript to English | Translate non-English transcripts before indexing |
| Semantic chunking sensitivity | Lower = more, smaller chunks |
| Answer language | English, Hindi, or the same language as the question |
| Optimise query with LLM | Turn query rewriting on or off |
| Contextual compression | Turn sentence-level filtering of retrieved chunks on or off |
| Chunks to retrieve (k) | How many chunks are searched per question |

## Design decisions

- **A custom semantic chunker instead of LangChain's `SemanticChunker`.** LangChain's version splits text on `. ? !`, which auto-generated captions and Hindi transcripts often lack, and it would drop the timestamps. This one works on timestamped segments, uses the same percentile-breakpoint method, and adds minimum and maximum chunk sizes.
- **Translate before embedding, not after retrieval.** Noisy Hindi auto-captions give weak embeddings. Translating once at indexing time improves retrieval for every later question and gives clean citations.
- **Query rewriting + contextual compression together.** Rewriting improves recall for vague questions, and compression removes the noise that wider retrieval brings in. In an earlier experiment, a MultiQueryRetriever alone pulled in irrelevant chunks.
- **A fallback when compression removes everything.** The app falls back to plain top-k retrieval, and the prompt still tells the model to say "I don't know" if nothing fits.
- **Citations come from metadata, not the model's memory.** Every chunk carries its start and end time, sources are sorted in video order, and `[S1]` labels are turned into YouTube links after generation.
- **The pipeline is separated from the UI.** `rag_core.py` holds all the logic, so the notebook and the Streamlit app run exactly the same code.

## Limitations and next steps

- **Whole-video summaries:** RAG sends only the top-k chunks to the LLM, so long videos get partial summaries. Next: map-reduce summarisation and routing summary questions to it.
- **Conversation memory in answers:** chat history currently feeds query rewriting, not the answer step, so replies about the bot's own previous answers ("so you missed it?") are weak.
- **Evaluation:** add a small test set and measure faithfulness and context precision with RAGAS or MLflow judges.
- **Hybrid search:** BM25 + FAISS (`EnsembleRetriever`) and a cross-encoder reranker.
- **Cost:** contextual compression makes one LLM call per retrieved chunk; `EmbeddingsFilter` is a cheaper alternative.

## Tech stack

Python · LangChain (core, openai, community, classic) · OpenAI (`gpt-5.4-nano`, `text-embedding-3-small`) · FAISS · Streamlit · youtube-transcript-api · Pydantic · NumPy

## Credits

Started from the RAG YouTube-chatbot project in the [CampusX](https://www.youtube.com/@campusx-official) LangChain playlist, then extended with translation, semantic chunking, query rewriting, contextual compression, timestamp citations and a Streamlit UI.
