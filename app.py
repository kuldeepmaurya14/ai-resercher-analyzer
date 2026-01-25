import streamlit as st
import os
import pinecone
from groq import Groq
import pdfplumber
import hashlib
import requests
import numpy as np
from dotenv import load_dotenv

load_dotenv()

@st.cache_resource
def init_clients():
    try:
        pc = pinecone.Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        index = pc.Index("research-papers")
        st.sidebar.success("✅ Pinecone connected")
    except Exception as e:
        st.sidebar.error(f"Pinecone error: {e}")
        index = None

    try:
        groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        st.sidebar.success("✅ Groq connected")
    except Exception as e:
        st.sidebar.error(f"Groq error: {e}")
        groq_client = None

    return index, groq_client

index, groq_client = init_clients()

st.set_page_config(page_title="AI Paper Analyzer", layout="wide")
st.title("🔬 AI Research Paper RAG System")
st.markdown("**Powered by Pinecone + Groq + Jina Embeddings**")

@st.cache_data
def get_embedding(text: str):
    """Jina AI embeddings"""
    api_key = os.getenv("EMBEDDING_API_KEY")
    
    if not api_key:
        st.error("❌ EMBEDDING_API_KEY not found")
        return None
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "jina-embeddings-v2-base-en",
        "input": [text],
        "encoding_type": "float"
    }
    
    try:
        resp = requests.post(
            "https://api.jina.ai/v1/embeddings",
            json=payload,
            headers=headers,
            timeout=30
        )
        
        if resp.status_code == 200:
            data = resp.json()
            embedding = data["data"][0]["embedding"]
            st.sidebar.success(f"✅ Embedding OK ({len(embedding)} dims)")
            return embedding
        else:
            error_msg = f"Jina API error {resp.status_code}: {resp.text[:150]}"
            st.sidebar.error(error_msg)
            return None
            
    except Exception as e:
        st.sidebar.error(f"Embedding error: {str(e)[:100]}")
        return None

def chunk_pdf(pdf_file):
    chunks = []
    try:
        with pdfplumber.open(pdf_file) as pdf:
            full_text = "\n".join([p.extract_text() or "" for p in pdf.pages[:20]])
        
        for i in range(0, len(full_text), 1000):
            chunk = full_text[i:i+1000].strip()
            if len(chunk) > 250:
                chunks.append({
                    "id": hashlib.md5(chunk.encode()).hexdigest()[:10],
                    "text": chunk,
                    "source": pdf_file.name
                })
    except Exception as e:
        st.error(f"PDF error: {e}")
    return chunks

# === UI ===
col1, col2 = st.columns(2)

with col1:
    st.header("📤 Upload & Index")
    
    pdf_files = st.file_uploader("Upload research PDFs", type="pdf", accept_multiple_files=True)
    
    if st.button("🔥 **INDEX PAPERS**", type="primary", use_container_width=True) and pdf_files:
        progress_bar = st.progress(0)
        all_vectors = []
        total_chunks = 0
        
        for pdf_idx, pdf in enumerate(pdf_files):
            st.info(f"📄 Processing: {pdf.name}")
            chunks = chunk_pdf(pdf)
            st.write(f"  → Found {len(chunks)} chunks")
            total_chunks += len(chunks)
            
            for chunk_idx, chunk in enumerate(chunks):
                emb = get_embedding(chunk["text"])
                
                if emb is None:
                    st.error(f"Failed to embed chunk {chunk_idx+1}. Skipping.")
                    continue
                
                if len(emb) != 768:  # Jina base = 768 dims
                    st.warning(f"Unexpected embedding size: {len(emb)}")
                    continue
                
                all_vectors.append({
                    "id": chunk["id"],
                    "values": emb,
                    "metadata": {
                        "text": chunk["text"],
                        "source": chunk["source"]
                    }
                })
                
                progress_bar.progress(min(len(all_vectors) / max(total_chunks, 1), 1.0))
        
        if not all_vectors:
            st.error("❌ No valid embeddings created. Check your EMBEDDING_API_KEY.")
        elif index is None:
            st.error("❌ Pinecone index not available.")
        else:
            # Upsert in batches
            batch_size = 30
            for i in range(0, len(all_vectors), batch_size):
                batch = all_vectors[i:i+batch_size]
                try:
                    index.upsert(vectors=batch)
                    st.success(f"✅ Batch {i//batch_size + 1} indexed")
                except Exception as e:
                    st.error(f"Upsert error: {e}")
            
            st.balloons()
            st.success(f"✅ **SUCCESS!** Indexed {len(all_vectors)} chunks from {len(pdf_files)} papers")

with col2:
    st.header("🤖 Query Papers")
    
    question = st.text_area(
        "Ask your question:",
        height=120,
        placeholder="What is the main contribution?\nHow does the methodology work?"
    )
    
    if st.button("💬 **ASK AI**", type="secondary", use_container_width=True) and question:
        if index is None:
            st.error("❌ Pinecone not available")
        elif groq_client is None:
            st.error("❌ Groq not available")
        else:
            with st.spinner("🔍 Searching papers and generating answer..."):
                # Get query embedding
                q_emb = get_embedding(question)
                
                if q_emb is None:
                    st.error("Failed to embed query")
                else:
                    # Search Pinecone
                    try:
                        matches = index.query(vector=q_emb, top_k=5, include_metadata=True)
                    except Exception as e:
                        st.error(f"Query error: {e}")
                        matches = None
                    
                    if matches and matches['matches']:
                        # Build context
                        sources = []
                        for m in matches['matches']:
                            sources.append(
                                f"**{m['metadata']['source']}** (relevance: {m['score']:.1%})\n"
                                f"{m['metadata']['text'][:400]}..."
                            )
                        
                        context = "\n\n".join(sources)
                        
                        # Generate answer with Groq
                        try:
                            resp = groq_client.chat.completions.create(
                                model="llama-3.1-8b-instant",
                                messages=[
                                    {
                                        "role": "system",
                                        "content": """You are an expert research assistant.
Your task:
1. Answer ONLY using the provided paper excerpts
2. Be precise and academic
3. Cite sources (mention paper names)
4. If info is not in excerpts, say so clearly"""
                                    },
                                    {
                                        "role": "user",
                                        "content": f"**Paper excerpts:**\n{context}\n\n**Question:** {question}\n\nProvide a detailed answer:"
                                    }
                                ],
                                max_tokens=1000,
                                temperature=0.2
                            )
                            
                            st.markdown("### 📝 **AI Research Answer**")
                            st.write(resp.choices[0].message.content)
                            
                            # Show sources
                            with st.expander("📚 **Source Documents**"):
                                for i, match in enumerate(matches['matches'][:5]):
                                    with st.expander(
                                        f"#{i+1} {match['metadata']['source']} "
                                        f"• Relevance: {match['score']:.1%}"
                                    ):
                                        st.write(match['metadata']['text'])
                        
                        except Exception as e:
                            st.error(f"Groq error: {e}")
                    else:
                        st.warning("No relevant papers found. Try uploading more PDFs or ask a different question.")

st.markdown("---")
st.markdown("""
**🎓 Perfect for AI fresher resume projects!**

Built with:
- **Pinecone** (vector database)
- **Jina Embeddings** (semantic search)
- **Groq** (fast LLM inference)

This demonstrates: RAG, vector search, LLM integration, production Python.
""")
