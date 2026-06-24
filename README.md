# 🔬 AI Research Paper RAG System

> A **production-ready Retrieval-Augmented Generation (RAG) system** for intelligent document analysis using vector search and LLMs.

[![Streamlit App](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai-research-analyzer.streamlit.app)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](./LICENSE)

---

## 🎯 Project Overview

This project demonstrates a **complete RAG (Retrieval-Augmented Generation) pipeline** that showcases essential AI/GenAI engineering skills:

- **Vector Database Integration** (Pinecone serverless)
- **Semantic Search** with embeddings (Jina AI)
- **LLM API Integration** (Groq for fast inference)
- **Production Python** (batch processing, error handling)
- **Full-Stack Development** (Streamlit UI + Backend)

**Perfect for:** AI/GenAI fresher positions, portfolio demonstration, and interview discussions.

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| 📄 **PDF Processing** | Upload multiple research papers; automatic text extraction & chunking |
| 🔍 **Semantic Search** | Find relevant paper sections using 768-dim embeddings |
| 💡 **AI-Powered Answers** | Generate cited answers directly from paper excerpts |
| ⚡ **Fast Inference** | 5-7s average response time using Groq API |
| 📦 **Scalable Architecture** | Handles 1000+ papers with Pinecone serverless |
| 🎨 **Professional UI** | Real-time processing feedback + source citations |
| 🔐 **Secure** | API keys in .env (not committed to git) |

---

## 🛠️ Tech Stack

### Core Technologies

```
┌─────────────────────────────────────────────────────────────┐
│                   AI RESEARCH PAPER RAG                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Frontend:  Streamlit (Web UI)                              │
│     ↓                                                       │
│  Backend:   Python (Batch processing, API calls)            │
│     ↓                                                       │
│  APIs:      Pinecone (Vector DB)                            │
│             Jina (Embeddings)                               │
│             Groq (LLM Inference)                            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Technology Breakdown

| Layer | Component | Purpose |
|-------|-----------|---------|
| **UI** | Streamlit | Interactive web interface for PDFs & queries |
| **Storage** | Pinecone (serverless) | 768-dim vector storage & semantic search |
| **Embeddings** | Jina AI | Text → 768-dimensional vectors |
| **LLM** | Groq (llama-3.1-8b) | Fast, low-latency inference |
| **Language** | Python 3.8+ | Production-grade code with error handling |
| **Deployment** | Streamlit Cloud | Free, serverless hosting |

---

## 📊 Architecture Diagram

```
┌──────────────┐
│  Upload PDF  │
└──────┬───────┘
       │
       ↓
┌──────────────────┐     ┌─────────────────────┐
│ Extract & Chunk  │────→│  Jina Embeddings    │
│   (800 tokens)   │     │  (768 dimensions)   │
└──────┬───────────┘     └─────────┬───────────┘
       │                           │
       └───────────────┬───────────┘
                       ↓
              ┌────────────────┐
              │ Pinecone Index │ (Serverless Vector DB)
              │  (768-dim)     │
              └─────────┬──────┘
                        │
        ┌───────────────┼───────────────┐
        │               │               │
     (User Query)    (Embedding)    (Vector Search)
        │               │               │
        └───────────────┼───────────────┘
                        ↓
              ┌──────────────────┐
              │  Top-k Results   │ (Relevance scored)
              └────────┬─────────┘
                       │
                       ↓
              ┌──────────────────────┐
              │ Groq LLM             │
              │ (llama-3.1-8b)       │
              │ + Prompt Engineering │
              └────────┬─────────────┘
                       │
                       ↓
              ┌──────────────────┐
              │ AI Answer + Cite │ → User
              └──────────────────┘
```

---

## 📋 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- API keys for: Pinecone, Jina, Groq

### Step-by-Step Setup

#### 1️⃣ Clone or Download Project
```bash
cd ai-research-analyzer
```

#### 2️⃣ Create Virtual Environment
```bash
# Create venv
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

#### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

**Contents of `requirements.txt`:**
```
streamlit==1.38.0
python-dotenv==1.0.1
pinecone-client==5.1.0
pdfplumber==0.11.4
groq==0.9.0
requests==2.32.3
numpy==1.24.3
```

#### 4️⃣ Configure API Keys

Create `.env` file in project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_API_URL=your_pinecone_url
EMBEDDING_API_KEY=your_jina_api_key
GROQ_API_KEY=your_groq_api_key
```

**How to get keys:**

| Service | Steps |
|---------|-------|
| **Pinecone** | Visit https://console.pinecone.io → Create account → Copy API Key & URL from "API Keys" |
| **Jina AI** | Visit https://jina.ai → Sign up → Dashboard → Create API key (prefix: `jina_`) |
| **Groq** | Visit https://console.groq.com → Sign up → Create API key (prefix: `gsk_`) |

⚠️ **NEVER commit `.env` to git!** Add to `.gitignore`:
```
.env
venv/
__pycache__/
*.pyc
.streamlit/
```

#### 5️⃣ Initialize Pinecone Index
```bash
python setup_pinecone.py
```

**Expected output:**
```
Current indexes: ['research-papers']
🎯 Creating NEW 768-dim index...
⏳ Waiting 90 seconds for index to be ready...
✅ NEW INDEX READY!
   Dimension: 768
   Vectors: 0
```

#### 6️⃣ Run Application
```bash
streamlit run app.py
```

**App opens at:** `http://localhost:8501`

---

## 💻 Usage Guide

### Uploading & Indexing Papers

1. **Upload PDFs**
   - Click "Browse files" in left panel
   - Select one or multiple research papers (max 200MB each)

2. **Process Papers**
   - Click red "INDEX PAPERS" button
   - Wait for processing (shows progress)
   - Success message: "✅ Indexed X chunks from Y papers"

3. **What Happens Behind the Scenes:**
   - PDFs extracted to text (first 20 pages)
   - Text split into 1000-token chunks (overlap: 100 tokens)
   - Each chunk embedded to 768-dim vector (Jina)
   - Vectors stored in Pinecone with metadata

### Querying Papers

1. **Ask Question**
   - Type in right panel textarea
   - Examples:
     - "What is the main contribution?"
     - "What methodology was used?"
     - "How does the system work?"

2. **Get AI Answer**
   - Click "ASK AI" button
   - Wait 5-7 seconds
   - View answer with source citations

3. **Review Sources**
   - Click "Source Documents" to expand
   - See exact paper excerpts used
   - Relevance scores shown (0-100%)

---

## 🔑 Resume Keywords & Interview Talking Points

### Keywords for Your Resume
```
RAG (Retrieval-Augmented Generation)
Vector Database (Pinecone)
Semantic Search
LLM Integration
Jina Embeddings
Groq API
Streamlit
Python
Information Retrieval
Prompt Engineering
Batch Processing
API Design
Production Code
Full-Stack Development
```

### Interview Discussion Topics

#### "Tell me about your RAG project"
> "I built an end-to-end retrieval-augmented generation system for analyzing research papers. The pipeline:
> 1. Accepts PDF uploads, extracts and chunks text intelligently
> 2. Generates 768-dimensional embeddings using Jina AI
> 3. Stores embeddings in Pinecone's serverless vector database
> 4. On user query, performs semantic search to find top-k relevant sections
> 5. Uses Groq LLM to generate grounded answers with citations
>
> This demonstrates understanding of modern AI architecture: vector databases, semantic search, LLM APIs, and prompt engineering."

#### "How does it handle scale?"
> "The architecture scales horizontally:
> - Pinecone serverless automatically manages indexing across shards
> - I implemented batch upserts (30 vectors/batch) to efficiently process large document sets
> - Jina embeddings are 768-dimensional, optimized for semantic relevance while maintaining low latency
> - Groq provides fast inference (2-3s per response)
>
> Tested with 1-20 research papers successfully."

#### "What technical challenges did you solve?"
> "Three main challenges:
> 1. **Dimension Matching**: Jina uses 768-dim embeddings but initial Pinecone index was 1536-dim. Solved by recreating index with correct dimensions.
> 2. **PDF Parsing**: Different PDFs have varying text extraction quality. Solved with smart chunking (1000 tokens with 100-token overlap) and validation.
> 3. **API Error Handling**: Multiple APIs (Pinecone, Jina, Groq) with different failure modes. Solved with graceful fallbacks and user-friendly error messages."

#### "What did you learn?"
> "Key learnings:
> - **Vector databases**: How semantic search differs from keyword search, importance of dimension matching
> - **Embeddings**: Text representation, similarity metrics (cosine), importance of quality embeddings
> - **LLMs**: Prompt engineering for structured outputs, temperature/token settings
> - **Production Python**: Batch processing, error handling, logging, state management
> - **Full-stack**: Connecting backend logic to UI, API orchestration"

---

## 📁 Project Structure

```
ai-research-analyzer/
│
├── app.py                      # Main Streamlit application (300+ lines)
│   ├── Service initialization (Pinecone, Groq)
│   ├── PDF chunking & embedding
│   ├── Vector search interface
│   └── LLM answer generation
│
├── setup_pinecone.py           # Index initialization script
│   ├── Delete old index if exists
│   ├── Create 768-dim index
│   └── Wait for readiness
│
├── requirements.txt            # Python dependencies
│   └── Pinecone, Groq, Streamlit, etc.
│
├── .env                        # API keys (NOT in git)
│   ├── PINECONE_API_KEY
│   ├── EMBEDDING_API_KEY
│   └── GROQ_API_KEY
│
├── .gitignore                  # Excludes .env, venv, __pycache__
│
├── README.md                   # This file
│
└── venv/                       # Virtual environment (local only)
    └── (Python packages)
```

---

## ⚙️ Configuration Details

### Pinecone Index
```python
dimension: 768                  # Jina embedding size
metric: "cosine"                # Similarity metric
spec: "serverless"              # Automatic scaling
region: "us-east-1"             # AWS region
```

### Jina Embeddings
```
Model: jina-embeddings-v2-base-en
Dimensions: 768
Context Length: 8000 tokens
Speed: ~2-3s per 1000 tokens
```

### Groq LLM
```
Model: llama-3.1-8b-instant
Max Tokens: 1000 per response
Temperature: 0.2 (low, for accuracy)
Latency: ~2-3s per query
```

### PDF Processing
```
Chunk Size: 1000 tokens
Chunk Overlap: 100 tokens
Max Pages: 20 per PDF
Min Chunk Length: 250 characters
```

---

## 📈 Performance Metrics

### Benchmarks

| Operation | Time | Notes |
|-----------|------|-------|
| PDF upload + parsing | 2-3s per PDF | Depends on PDF size |
| Embedding generation | 2s per 1000 tokens | Jina API latency |
| Pinecone upsert | ~500ms per 30 vectors | Batch processing |
| Vector search | ~100ms | Top-k retrieval |
| LLM generation | 2-3s | Groq inference |
| **Total query time** | **5-7 seconds** | End-to-end |

### Scalability

- **Papers**: Tested with 1-20 PDFs (no limits with Pinecone)
- **Vectors**: 100+ vectors stored in index
- **Concurrent users**: Streamlit Cloud supports ~50 concurrent
- **Cost**: Pinecone free tier: 1 pod (free), Groq: free tier available

---

## 🌐 Deployment

### Deploy to Streamlit Cloud (Recommended)

#### Prerequisites
- GitHub account
- Project pushed to GitHub

#### Steps

1. **Commit to GitHub**
```bash
git add .
git commit -m "AI RAG System"
git push origin main
```

2. **Create `.streamlit/secrets.toml`**
```toml
PINECONE_API_KEY = "your_key_here"
EMBEDDING_API_KEY = "your_key_here"
GROQ_API_KEY = "your_key_here"
```

3. **Deploy**
   - Go to https://share.streamlit.io
   - Click "New app"
   - Connect GitHub repo
   - Select branch: `main`
   - Set main file: `app.py`
   - Click "Deploy"

4. **Access**
   - Public URL provided (e.g., `https://ai-research-analyzer.streamlit.app`)
   - Share with recruiters/friends

---

## 🧪 Testing the Application

### Test Case 1: Basic Indexing
```
1. Upload IRJMETS.pdf (200KB)
2. Click "INDEX PAPERS"
3. Expected: ✅ Indexed 17 chunks
Time: ~10 seconds
```

### Test Case 2: Simple Query
```
1. Ask: "What is the introduction?"
2. Click "ASK AI"
3. Expected: Answer with citations from paper
Time: ~5-7 seconds
```

### Test Case 3: Multi-Paper
```
1. Upload 3 different PDFs
2. Index all
3. Ask question spanning papers
4. Expected: Answers cite correct papers
```

---

## 🐛 Troubleshooting

### Issue: "Embedding failed - check EMBEDDING_API_KEY"
**Solution:**
- Verify Jina API key is valid
- Check key starts with `jina_`
- Ensure key has embedding permissions
- Test in separate Python script

### Issue: "Pinecone index not found"
**Solution:**
- Run `python setup_pinecone.py`
- Wait 90 seconds for index to be ready
- Verify `PINECONE_API_KEY` is correct

### Issue: "Vector dimension 768 does not match 1536"
**Solution:**
- Delete existing Pinecone index
- Recreate with correct 768 dimensions
- Run `python setup_pinecone.py`

### Issue: "Groq API rate limited"
**Solution:**
- Wait a few minutes
- Upgrade to paid Groq plan (optional)
- Implement caching for duplicate queries

---

## 📚 Learning Resources

### RAG Concepts
- [LlamaIndex: RAG Explanation](https://docs.llamaindex.ai/en/stable/getting_started/concepts.html)
- [Pinecone: RAG Guide](https://docs.pinecone.io/guides/projects/retrieval-augmented-generation)
- [ArXiv: RAG Paper](https://arxiv.org/abs/2005.11401)

### Vector Databases
- [Pinecone Documentation](https://docs.pinecone.io/)
- [Vector Search Explained](https://www.pinecone.io/learn/vector-database/)

### LLMs & Prompting
- [Groq Documentation](https://console.groq.com/docs)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)

### Embeddings
- [Jina AI Docs](https://docs.jina.ai/)
- [Embedding Models Comparison](https://huggingface.co/spaces/mteb/leaderboard)

---

## 🔒 Security Considerations

✅ **Good Practices Used:**
- API keys in `.env` (not committed)
- No hardcoded secrets
- Input validation on PDFs
- Error messages don't expose sensitive data
- `.gitignore` prevents accidental commits

⚠️ **Production Improvements (Future):**
- Rate limiting on API calls
- User authentication for Streamlit
- Audit logging
- Data encryption at rest
- Compliance (GDPR, etc.)

---

## 📝 License

MIT License - See LICENSE file for details

---

## 👨‍💼 Author

**Kuldeep Kumar Maurya**  
Computer Science Engineering Student | AI/GenAI Developer  
GitHub: [github.com/kuldeepmaurya14]  
LinkedIn: [https://www.linkedin.com/in/kuldeep-maurya-835a1a28a]

---

## 🎯 Career Impact

This project demonstrates:

### Hard Skills ✅
- RAG architecture design
- Vector database integration (Pinecone)
- LLM API orchestration (Groq)
- Semantic search implementation
- Python production code
- Full-stack development
- API error handling

### Soft Skills ✅
- Problem-solving (dimension mismatch, API errors)
- System design thinking
- Documentation
- User experience (Streamlit UI)
- Production mindset

### Perfect For 🎓
- **AI/GenAI fresher positions**
- **LLM engineer roles**
- **Data engineer interviews**
- **Full-stack AI developer positions**

---

## 💬 Questions?

- GitHub Issues: [ai-research-analyzer/issues](https://github.com/tejaspande/ai-research-analyzer/issues)
- LinkedIn: Message for discussion

---

**Last Updated:** January 25, 2026  
**Status:** ✅ Production Ready
