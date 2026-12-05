"""
YouTube Chatbot (RAG) - Streamlit app
Run locally:   streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    IpBlocked,
    RequestBlocked,
    TranscriptsDisabled,
)

import rag_core as rc

load_dotenv()
st.set_page_config(page_title="YouTube Chatbot", page_icon="🎬", layout="wide")


# ----------------------------------------------------------------------------------------
# Secrets: Streamlit Cloud uses st.secrets, local runs use .env
# ----------------------------------------------------------------------------------------
def get_secret(name: str) -> str | None:
    # load_if_toml_exists() checks quietly, so no "No secrets found" box when running locally
    if st.secrets.load_if_toml_exists() and name in st.secrets:
        return st.secrets[name]
    return os.getenv(name)


def get_proxy_config():
    """YouTube blocks most cloud IPs. A residential proxy (e.g. Webshare) fixes that."""
    user, pwd = get_secret("WEBSHARE_PROXY_USERNAME"), get_secret("WEBSHARE_PROXY_PASSWORD")
    if user and pwd:
        from youtube_transcript_api.proxies import WebshareProxyConfig
        return WebshareProxyConfig(proxy_username=user, proxy_password=pwd)
    url = get_secret("PROXY_URL")
    if url:
        from youtube_transcript_api.proxies import GenericProxyConfig
        return GenericProxyConfig(http_url=url, https_url=url)
    return None


@st.cache_data(show_spinner=False, ttl=3600)
def cached_transcript(video_id: str):
    return rc.fetch_transcript(video_id, ("en", "hi"), proxy_config=get_proxy_config())


# ----------------------------------------------------------------------------------------
# Sidebar: settings
# ----------------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = get_secret("OPENAI_API_KEY")
    if not api_key:
        api_key = st.text_input("OpenAI API key", type="password",
                                help="Used only in this session, never stored.")

    model = st.selectbox("Chat model", ["gpt-5.4-nano", "gpt-4o-mini", "gpt-5.4-mini"],
                         help="gpt-5.4-nano: newest and cheapest. gpt-4o-mini: no reasoning tokens.")

    st.subheader("Indexing")
    translate = st.toggle("Translate transcript to English", value=True,
                          help="Translates non-English transcripts with the LLM before indexing. "
                               "Cleans up noisy auto-captions too. Ignored for English videos.")
    percentile = st.slider("Semantic chunking sensitivity", 70, 95, 85, step=5,
                           help="Lower = more, smaller chunks (splits on smaller topic changes).")

    st.subheader("Answering")
    answer_language = st.selectbox("Answer language", ["English", "Hindi", "Same as question"])
    use_rewrite = st.toggle("Optimise query with LLM", value=True)
    use_compression = st.toggle("Contextual compression", value=True,
                                help="An LLM keeps only the relevant sentences of each retrieved chunk.")
    k = st.slider("Chunks to retrieve (k)", 2, 10, 5)
    show_debug = st.toggle("Show how each answer was found", value=True)


# ----------------------------------------------------------------------------------------
# Main: video input and indexing
# ----------------------------------------------------------------------------------------
st.title("🎬 Chat with any YouTube video")
st.caption("RAG with semantic chunking · FAISS · LLM query rewriting · contextual compression · "
           "answers with clickable timestamp citations")

url = st.text_input("YouTube link or video ID", placeholder="https://www.youtube.com/watch?v=...")
build = st.button("Process video", type="primary", disabled=not (url and api_key))
if not api_key:
    st.info("Add your OpenAI API key in the sidebar to start.")

index_key = None
if url:
    try:
        video_id = rc.extract_video_id(url)
        index_key = (video_id, translate, percentile, model)
    except ValueError as e:
        st.error(str(e))
        video_id = None

if build and index_key:
    llm, emb = rc.make_llm(model, api_key), rc.make_embeddings(api_key)
    try:
        with st.status("Building the knowledge base...", expanded=True) as status:
            st.write("1/4 Fetching transcript")
            snippets, lang, generated = cached_transcript(video_id)
            segments = rc.group_snippets(snippets)
            st.write(f"   ↳ {rc.language_name(lang)} transcript "
                     f"({'auto-generated' if generated else 'manual'}), {len(snippets)} caption lines")

            index_language = rc.language_name(lang)
            if translate and not lang.startswith("en"):
                st.write(f"2/4 Translating {index_language} → English")
                bar = st.progress(0.0)
                
                segments, errors = rc.translate_segments(segments, llm, "English",
                                                         progress=bar.progress)
                n_batches = -(-len(segments) // 25)
                if len(errors) == n_batches:
                    st.warning("Translation failed, so the original transcript is indexed instead. "
                               f"Error: {errors[0][:300]}")
                    index_language = rc.language_name(lang)
                else:
                    if errors:
                        st.warning(f"{len(errors)} of {n_batches} translation batches failed and "
                                   f"kept the original text. First error: {errors[0][:300]}")
                    index_language = "English"
            else:
                st.write("2/4 Translation skipped")

            st.write("3/4 Semantic chunking")
            chunks = rc.semantic_chunk(segments, emb, breakpoint_percentile=percentile)
            st.write(f"   ↳ {len(chunks)} chunks")

            st.write("4/4 Embedding and storing in FAISS")
            store = rc.build_vector_store(chunks, emb)
            status.update(label=f"Ready: {len(chunks)} chunks indexed", state="complete",
                          expanded=False)

        st.session_state.update(
            index_key=index_key, store=store, chunks=chunks, video_id=video_id,
            index_language=index_language, messages=[],
        )
    except (IpBlocked, RequestBlocked):
        st.error("YouTube blocked the transcript request from this server's IP. This is common "
                 "on cloud hosts. Add proxy credentials in the app secrets (see README), or run "
                 "the app locally.")
    except TranscriptsDisabled:
        st.error("This video has no captions, so there is no transcript to chat with.")
    except CouldNotRetrieveTranscript as e:
        st.error(f"Could not get the transcript: {type(e).__name__}")
    except Exception as e:
        st.error(f"Something went wrong: {e}")

ready = "store" in st.session_state and st.session_state.get("index_key") == index_key

# ----------------------------------------------------------------------------------------
# Chat
# ----------------------------------------------------------------------------------------
if ready:
    vid = st.session_state.video_id
    left, right = st.columns([2, 3])
    with left:
        st.video(f"https://www.youtube.com/watch?v={vid}")
        with st.expander(f"Browse the {len(st.session_state.chunks)} chunks"):
            for d in st.session_state.chunks:
                ts = rc.format_timestamp(d.metadata["start"])
                st.markdown(f"**[{ts}]({rc.youtube_link(vid, d.metadata['start'])})** "
                            f"{d.page_content[:300]}{'...' if len(d.page_content) > 300 else ''}")

    question = st.chat_input("Ask something about the video")  # pinned to the bottom of the page

    with right:
        def render_extra(msg):
            if not show_debug or "sources" not in msg:
                return
            with st.expander("How this answer was found"):
                st.markdown(f"**Search query used:** `{msg['search_query']}`")
                st.caption("Compressed by the LLM to the relevant sentences"
                           if msg["compressed"] else "Full chunks (no compression)")
                for s in msg["sources"]:
                    st.markdown(f"**{s['label']} · [{s['timestamp']}]({s['url']})** {s['text']}")

        if not st.session_state.messages and not question:
            st.markdown("**Try asking:** *What is this video about?* · *Summarise the key points* · "
                        "*Is topic X discussed? Where?*")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                render_extra(msg)

        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            history = "\n".join(f"{m['role']}: {m['content'][:300]}"
                                for m in st.session_state.messages[-5:-1])
            lang = ("the same language as the question" if answer_language == "Same as question"
                    else answer_language)

            with st.chat_message("assistant"):
                with st.spinner("Rewriting query, retrieving, compressing, answering..."):
                    try:
                        result = rc.answer_question(
                            question, st.session_state.store, rc.make_llm(model, api_key),
                            video_id=vid, index_language=st.session_state.index_language,
                            answer_language=lang, k=k, use_rewrite=use_rewrite,
                            use_compression=use_compression, history=history,
                        )
                        content = rc.link_citations(result["answer"], result["sources"])
                        msg = {"role": "assistant", "content": content, **result}
                    except Exception as e:
                        msg = {"role": "assistant", "content": f"⚠️ Error: {e}"}
                st.markdown(msg["content"])
                render_extra(msg)
            st.session_state.messages.append(msg)
elif url and index_key and "store" in st.session_state:
    st.info("Settings or video changed. Click **Process video** to rebuild the index.")
