import streamlit as st
import os
from groq import Groq

# Initialize modules from our codebase
from ingestion import ingest_data
from retrieval import HybridRetriever
from evaluation import check_hallucination_llm, check_hallucination_cross_encoder, check_ensemble
from config import GROQ_MODEL, GROQ_API_KEY, ARXIV_QUERY, CHROMA_DB_DIR, COLLECTION_NAME

st.set_page_config(page_title="Arxiv RAG (LLM)", layout="wide")

st.title("Arxiv RAG with Advanced Hallucination Detection")

# Setup Sidebar
with st.sidebar:
    st.header("Settings")

    st.subheader("RAG Options")
    top_k = st.slider("Top K Documents Retrieved", 1, 10, 5)
    use_reranker = st.checkbox("Use Cross-Encoder Reranker", value=True)
    
    st.subheader("Hallucination Defense")
    eval_mode = st.radio("Detection Strategy", ["LLM-as-a-Judge", "Local Cross-Encoder Validator", "Ensemble"])
    
    st.subheader("Knowledge Base")
    st.caption(f"**Indexed Topic:** `{ARXIV_QUERY}`")
    use_full_text = st.checkbox("Ingest Full PDF Text (Slower)", value=False, help="By default only abstracts are ingested.")
    if st.button("Initialize / Update Knowledge Base"):
        with st.spinner("Fetching Arxiv papers and building ChromaDB..."):
            ingestion_status = ingest_data(use_full_text=use_full_text)
            if ingestion_status:
                st.success("Knowledge Base is ready!")
            else:
                st.error("Failed to build Knowledge Base.")

    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        kb_collection = client.get_collection(name=COLLECTION_NAME)
        all_docs = kb_collection.get()
        if all_docs and all_docs['metadatas']:
            titles = set(m.get("title", "Unknown Request") for m in all_docs['metadatas'] if m)
            with st.expander(f"📚 View Knowledge Base Content ({len(titles)} papers)"):
                for t in sorted(list(titles)):
                    st.write(f"• {t}")
    except Exception:
        pass

st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    query = st.text_input("Enter your research question (e.g. 'What are the latest techniques in LLM reasoning?'):")

    if st.button("Search & Answer") and query:
        with st.spinner("Retrieving relevant documents (Hybrid Search)..."):
            retriever = HybridRetriever()
            docs, doc_ids = retriever.search(query, top_k=top_k)
            
            if not docs:
                st.warning("No documents retrieved. Make sure to Initialize the Knowledge Base first.")
                st.stop()
                
            if use_reranker:
                st.info("Re-ranking results...")
                ranked_docs = retriever.rerank(query, docs, top_k=top_k)
                context = "\n\n".join(ranked_docs)
            else:
                context = "\n\n".join(docs[:top_k])
                
        with st.spinner("Generating Answer via Groq..."):
            client = Groq(api_key=GROQ_API_KEY)
            sys_prompt = "You are a scientific AI assistant. Synthesize a comprehensive answer based ONLY on the provided context."
            user_prompt = f"Context:\n{context}\n\nQuestion:\n{query}"
            
            completion = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2
            )
            answer = completion.choices[0].message.content
            
            st.subheader("Generated Answer")
            st.write(answer)
            
        with st.spinner(f"Running Hallucination Detection ({eval_mode})..."):
            if eval_mode == "LLM-as-a-Judge":
                score, reason = check_hallucination_llm(context, answer)
            elif eval_mode == "Local Cross-Encoder Validator":
                score, reason = check_hallucination_cross_encoder(context, query, answer)
            else:
                score, reason = check_ensemble(context, query, answer)
                
            st.subheader("Hallucination / Confidence Score")
            
            score_percent = score * 100
            if score_percent > 80:
                st.success(f"High Confidence: {score_percent:.1f}%")
            elif score_percent > 50:
                st.warning(f"Medium Confidence: {score_percent:.1f}%")
            else:
                st.error(f"Low Confidence (Potential Hallucination): {score_percent:.1f}%")
                
            st.markdown(f"**Reasoning:**\n{reason}")

        # Store retrieved contexts into session state for sidebar to display
        st.session_state['retrieved_contexts'] = context

with col2:
    st.subheader("Sources Used")
    if 'retrieved_contexts' in st.session_state:
        st.info("The following research papers and chunks were used for augmented generation:")
        # Display each paper clearly
        papers = st.session_state['retrieved_contexts'].split('\n\n')
        for idx, paper in enumerate(papers):
            with st.expander(f"Source Document {idx+1}"):
                st.write(paper)
    else:
        st.write("No sources used yet. Run a search to see the papers here.")
