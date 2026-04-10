import arxiv
import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME, ARXIV_QUERY, MAX_RESULTS
import uuid
import os
import PyPDF2

def extract_text_from_pdf(pdf_path):
    try:
        text = ""
        with open(pdf_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        return text
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
        return ""

def ingest_data(use_full_text=False):
    print("Initializing Chroma client...")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME)
    
    print("Creating collection...")
    # use get_or_create to avoid recreating if it exists
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )

    # To simplify the update process, if they want full-text we clear old or just ingest again. 
    # Let's count existing docs
    print(f"Collection currently has {collection.count()} items.")

    print(f"Querying Arxiv for: {ARXIV_QUERY}")
    client_arxiv = arxiv.Client()
    search = arxiv.Search(
        query=ARXIV_QUERY,
        max_results=MAX_RESULTS,
        sort_by=arxiv.SortCriterion.Relevance
    )
    
    documents = []
    metadatas = []
    ids = []
    
    os.makedirs("tmp_pdfs", exist_ok=True)
    
    for result in client_arxiv.results(search):
        doc_id = str(uuid.uuid4())
        
        body_text = result.summary
        
        if use_full_text:
            print(f"Downloading PDF for {result.title}...")
            # Arxiv API allows downloading PDF
            pdf_path = f"tmp_pdfs/{doc_id}.pdf"
            try:
                result.download_pdf(dirpath="tmp_pdfs", filename=f"{doc_id}.pdf")
                pdf_text = extract_text_from_pdf(pdf_path)
                if pdf_text.strip():
                    body_text = pdf_text
                    # Chunking might be needed for full text because it's too long
                    # For a demo, we will truncate or store first 2000 words to avoid hitting Chroma embedding limit.
                    words = body_text.split()
                    if len(words) > 1000:
                        body_text = " ".join(words[:1000])
            except Exception as e:
                print(f"Failed to download/parse PDF for {result.title}: {e}")
                body_text = result.summary # fallback to abstract
                
        text = f"Title: {result.title}\nAuthors: {', '.join([a.name for a in result.authors])}\nContent: {body_text}"
        metadata = {
            "title": result.title,
            "url": result.entry_id,
            "published": str(result.published)
        }
        documents.append(text)
        metadatas.append(metadata)
        ids.append(doc_id)
        
    if documents:
        print(f"Inserting {len(documents)} documents into Chroma...")
        batch_size = 50
        for i in range(0, len(documents), batch_size):
            collection.add(
                documents=documents[i:i+batch_size],
                metadatas=metadatas[i:i+batch_size],
                ids=ids[i:i+batch_size]
            )
        print("Ingestion complete.")
        return True
    else:
        print("No documents found from Arxiv.")
        return False

if __name__ == "__main__":
    ingest_data(use_full_text=False)
