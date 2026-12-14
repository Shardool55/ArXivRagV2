import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "arxiv_cs_llm"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Arxiv query parameters
ARXIV_QUERY = 'all:"Large Language Models" OR all:"LLM"'
MAX_RESULTS = 100

# Hallucination Detection defaults
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
	try:
		GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
	except (FileNotFoundError, KeyError):
		GROQ_API_KEY = None
GROQ_MODEL = "llama-3.3-70b-versatile"
