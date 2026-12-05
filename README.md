# 🎬 YouTube Video Chatbot (RAG)

Chat with any YouTube video. Paste a link, ask questions, and get answers **grounded in the video's transcript**, with **clickable timestamp citations** that jump to the exact moment in the video.

Works with **Hindi and other non-English videos**: the transcript is translated to English before indexing, and answers can be given in English or Hindi.

![Demo](demo.png)

> **Live app:** _add your Streamlit link here_. The hosted version may not be able to fetch transcripts, because YouTube blocks cloud servers ([why](#why-youtube-blocks-the-hosted-app)). The app works fully when run locally.

---

## What it does

1. Paste a YouTube link and click **Process video**.
2. The app fetches the transcript, translates it if needed, splits it into topic-based chunks and indexes them in FAISS.
3. Ask anything: *"Summarise this video"*, *"Is Brighton discussed?"*, *"What did he say about the midfield?"*
4. Every answer cites its sources as links like **[12:47]**. Click one to open the video at that second.

## Example

**Video:** *"India's Newest Fighter: What Tejas Mk1A Does That the JF-17..."* (Military Verified)

**Question:** *Is the Tejas Mk1A better than the JF-17?*

**Answer (abridged):**
> I don't know from the transcript whether the Tejas Mk1A is definitively "better" than the JF-17, because the video frames the comparison as "on paper" vs "combat proof." [17:45] [10:26]
>
> - **On paper, Mk1A is strong:** AESA radar, Astra missile, jammer pod, chaff and flares, air-to-air refuelling. [17:45]
> - **But combat proof is limited:** "Almost none of this is combat-proven"... "Its squadron hours are still zero." [17:45]
> - **The Mk1A may be closer than ahead:** it "only catches up" and "draws level with Pakistan's JF-17 Block III, not ahead of the J-10C." [10:26] [17:45]

What this shows:
- **Grounded answers:** the model doesn't give its own opinion on an opinion question. It reports what the speaker actually says.
- **Quotes plus clickable timestamps**, so every claim can be checked in the video.
- **Honest uncertainty:** when the transcript doesn't support a clear verdict, it says so instead of making one up.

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

**Windows one-click launcher (optional):** create a `start_chatbot.bat` file (keep it out of the repo):
```bat
@echo off
cd /d "C:\path\to\youtube-rag-chatbot"
"C:\path\to\your\env\python.exe" -m streamlit run app.py
pause
```
Then double-click it to start the app.

## Deploy on Streamlit Community Cloud

1. Push the repo to GitHub. `.env` is excluded by `.gitignore`; never commit your API key.
2. On [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick this repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python 3.11 and add this secret:
   ```toml
   OPENAI_API_KEY = "sk-..."
   ```
4. Click **Deploy**.

**Note:** the deployed app will probably show *"YouTube blocked the transcript request"*. See the next section.

## Why YouTube blocks the hosted app

The app works on a laptop but usually fails on Streamlit Cloud. The code is the same in both places; the difference is **where the request comes from**.

| | Running locally | Running on Streamlit Cloud |
|---|---|---|
| IP address | Home or mobile internet (**residential**) | Data-centre (**cloud**: AWS, GCP...) |
| How YouTube sees it | A normal viewer | Probably a bot or scraper |
| Result | ✅ Transcript returned | ❌ `RequestBlocked` / `IpBlocked` |

YouTube blocks most data-centre IP ranges on purpose to stop large-scale scraping, so any app hosted on a cloud platform (Streamlit Cloud, Hugging Face Spaces, Render, AWS) hits the same limit. Commercial "chat with YouTube" products get around it by paying for residential proxy networks. Google's own tools avoid it because Google owns YouTube.

**Options:**
1. **Run locally** (free, works for any video with captions). This is how the app is used now.
2. **Residential proxy** (paid, about $3–6/month). Buy a *rotating residential* plan (e.g. Webshare) and add it to the app secrets:
   ```toml
   WEBSHARE_PROXY_USERNAME = "..."
   WEBSHARE_PROXY_PASSWORD = "..."
   # or any other proxy:
   # PROXY_URL = "http://user:pass@host:port"
   ```
   The app picks these up automatically; no code change is needed.
3. **Transcript upload fallback** (planned): let users upload a caption file (`.srt`/`.vtt`) when the link is blocked.

**Videos without captions:** some videos have no captions at all (no CC button on YouTube). The app reports *"This video has no captions"*. Supporting them would need speech-to-text on the audio (e.g. OpenAI `gpt-4o-mini-transcribe`), which is listed under next steps.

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

- **Videos without captions:** add a speech-to-text fallback (download the audio and transcribe it).
- **Hosted transcript access:** add the caption-file upload fallback, or a residential proxy (see above).
- **Whole-video summaries:** RAG sends only the top-k chunks to the LLM, so long videos get partial summaries. Next: map-reduce summarisation and routing summary questions to it.
- **Conversation memory in answers:** chat history currently feeds query rewriting, not the answer step, so replies about the bot's own previous answers ("so you missed it?") are weak.
- **Evaluation:** add a small test set and measure faithfulness and context precision with RAGAS or MLflow judges.
- **Hybrid search:** BM25 + FAISS (`EnsembleRetriever`) and a cross-encoder reranker.
- **Cost:** contextual compression makes one LLM call per retrieved chunk; `EmbeddingsFilter` is a cheaper alternative.

## Tech stack

Python · LangChain (core, openai, community, classic) · OpenAI (`gpt-5.4-nano`, `text-embedding-3-small`) · FAISS · Streamlit · youtube-transcript-api · Pydantic · NumPy

## Credits

Started from the RAG YouTube-chatbot project in the [CampusX](https://www.youtube.com/@campusx-official) LangChain playlist, then extended with translation, semantic chunking, query rewriting, contextual compression, timestamp citations and a Streamlit UI.
