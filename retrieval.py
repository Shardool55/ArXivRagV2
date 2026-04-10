import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME
from rank_bm25 import BM25Okapi
import numpy as np

class HybridRetriever:
    def __init__(self):
        try:
            self.client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
            self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME)
            self.collection = self.client.get_collection(name=COLLECTION_NAME, embedding_function=self.emb_fn)
            
            # Load all documents for sparse retrieval index
            print("Loading all documents for BM25 index...")
            docs = self.collection.get()
            self.all_documents = docs['documents']
            self.all_ids = docs['ids']
            self.all_metadatas = docs['metadatas']
            
            if not self.all_documents:
                print("Warning: Collection is empty.")
                self.all_documents = []
                self.all_ids = []
            else:
                tokenized_corpus = [doc.lower().split() for doc in self.all_documents]
                self.bm25 = BM25Okapi(tokenized_corpus)
        except Exception as e:
            print(f"Error initializing HybridRetriever: {e}")
            self.all_documents = []

    def search(self, query: str, top_k: int = 5):
        if not self.all_documents:
            return [], []

        # 1. Dense Search
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k * 2
        )
        dense_docs = results['documents'][0]
        dense_ids = results['ids'][0]
        
        # 2. Sparse Search (BM25)
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]
        
        # Combine results securely using a set to maintain uniqueness
        combined_candidates = set(dense_ids)
        for idx in bm25_top_indices:
            combined_candidates.add(self.all_ids[idx])
            
        candidate_docs = []
        candidate_ids = []
        for id in combined_candidates:
            idx = self.all_ids.index(id)
            candidate_docs.append(self.all_documents[idx])
            candidate_ids.append(id)
            
        return candidate_docs, candidate_ids

    def rerank(self, query: str, docs: list, top_k: int = 3):
        if not docs:
            return []
        
        from sentence_transformers import CrossEncoder
        # Load an efficient small cross-encoder for reranking
        model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        pairs = [[query, doc] for doc in docs]
        scores = model.predict(pairs)
        
        # Sort documents by their re-ranked score in descending order
        ranked_indices = np.argsort(scores)[::-1]
        ranked_docs = [docs[i] for i in ranked_indices][:top_k]
        
        return ranked_docs
