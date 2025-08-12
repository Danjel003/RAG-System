import os
import sys

# Add the project root to PYTHONPATH so 'app' imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from app.load_docs import load_markdown_documents

# Load environment variables from .env
load_dotenv()

# Correctly get the GOOGLE_API_KEY from env vars (use the key name, not the value)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("Missing GOOGLE_API_KEY in .env file")

# Load and chunk markdown documents from the 'data' folder
docs = load_markdown_documents(folder_path="data")
print(f"Loaded {len(docs)} document chunks.")

# Initialize Gemini embeddings model with your Google API key
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY,
)

print("Generating embeddings and building FAISS index...")

# Embed documents and create FAISS index
vectorstore = FAISS.from_documents(docs, embedding_model)

# Save the FAISS index locally
vectorstore.save_local("faiss_index")
print("FAISS index saved to ./faiss_index")
