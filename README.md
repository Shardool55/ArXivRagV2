# Arxiv RAG with Advanced Hallucination Detection

A robust Retrieval-Augmented Generation (RAG) application that dynamically fetches research papers directly from Arxiv, embeds them into a local vector database, and uses state-of-the-art LLMs (powered by Groq) to synthesize accurate responses. To ensure fidelity, it leverages industry-standard information retrieval mechanisms paired with highly advanced multi-layered hallucination detection ensembles.

## 🚀 Key Features

*   **Dynamic Knowledge Ingestion**: Query direct Arxiv APIs to establish a knowledge base around target computer science topics (default: *Large Language Models*).
*   **Flexible Extraction Mechanism**: Parses either lightweight abstract summaries natively or explicitly downloads and parses full-length PDF text logic dynamically using `PyPDF2`.
*   **Advanced Hybrid Retrieval (Reciprocal Rank Fusion)**:
    *   **Dense Search**: Semantic similarity embeddings via `sentence-transformers` and ChromaDB.
    *   **Sparse Search**: Exact keyword/frequency matching optimized via traditional BM25.
*   **Neural Re-ranking Pipeline**: Trims and re-sorts initial hits via `cross-encoder/ms-marco-MiniLM-L-6-v2` to fetch the highest relevant passage contexts.
*   **Defense-in-Depth Hallucination Detection**:
    *   **LLM-as-a-Judge**: Queries LLaMa-3.3-70b directly to logically analyze support and extract deterministic confidence scoring based on deductive reasoning.
    *   **Local Cross-Encoder Validator**: Zero-shot NLI (Natural Language Inference) emulation bypassing external Hub issues, evaluating raw semantic passage entailment logically.
    *   **Ensemble Evaluation**: Combines both strategies harmoniously to provide ultra-robust sanity checks and display confidence transparency.
*   **Transparent UI**: Lightning-fast Streamlit interface displaying exact retrieved paper sources, current topic contexts, and explicit model reasoning parameters.

## 🛠️ Technologies Used

*   **Frontend**: Streamlit
*   **LLM Provider**: Groq API (`llama-3.3-70b-versatile`)
*   **Vector Database**: ChromaDB (Persistent Local Installation)
*   **Embedding Space**: HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
*   **Sparse Retrieval**: `rank_bm25`
*   **Reranking & Inference Models**: HF Cross-Encoders (`ms-marco-MiniLM-L-6-v2`) via PyTorch
*   **Data Parsing**: python `arxiv` package, `PyPDF2`, `urllib`

## ⚙️ Setup and Installation

1.  **Clone / Setup Environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: PyTorch is explicitly installed targeting the CPU index logic if GPU overhead isn't available).*
3.  **Config Setup (`config.py`)**:
    *   Update `GROQ_API_KEY` to your specific Groq Key.
    *   Update `ARXIV_QUERY` to target the specific CS research domains.
4.  **Run Application**:
    ```bash
    streamlit run app.py
    ```

## 📚 Usage Workflow

1.  Launch the application.
2.  Expand the **Knowledge Base** tools in the left sidebar and hit **"Initialize / Update Knowledge Base"**. This caches the vectors and sets up BM25 locally.
3.  Optional: Tick the "Full PDF Text" parameter if deep-dive contextual responses are required (takes significantly longer to parse).
4.  Choose your desired Hallucination Detection strategy.
5.  Enter a question in the main search bar relating to the domain to view the Hybrid-Retrieved synthesis. Read the embedded reasoning block for confidence metrics!
