
# ------------------------------------------------------------
# Capstone Project SimpliLearn Purdue University 
# Course Advanced Generative AI
# David Knecht May/June 2026 
# ------------------------------------------------------------


import os
import time
import warnings
from dotenv import load_dotenv
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "BI_analytics_pdf_folder"
FAISS_INDEX_PATH = BASE_DIR / "faiss_index"

warnings.filterwarnings("ignore")


# -----------------------------
# 1. Load API key
# -----------------------------

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise ValueError("Missing GEMINI_API_KEY")


# -----------------------------
# 2. Create embedding model
# -----------------------------

google_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=gemini_api_key
)


# -----------------------------
# 3. Load and split documents
# -----------------------------

def load_and_split_documents():
    
    doc_loader = DirectoryLoader(
        str(PDF_FOLDER),
        glob="./*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = doc_loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=170
    )

    texts = text_splitter.split_documents(documents)

    print(f"Loaded {len(documents)} documents")
    print(f"Created {len(texts)} text chunks")

    return texts


# -----------------------------
# 4. Create embeddings in batches
# -----------------------------

def create_embeddings_in_batches(texts):
    all_texts = [text.page_content for text in texts]

    text_embeddings = []

    batch_size = 10
    sleep_between_batches = 10
    max_retries = 3

    print(f"Total chunks to embed: {len(all_texts)}")

    for i in range(0, len(all_texts), batch_size):
        batch_number = i // batch_size + 1
        batch = all_texts[i:i + batch_size]

        print(f"Processing batch {batch_number} ({len(batch)} chunks)")

        retries = 0

        while retries < max_retries:
            try:
                batch_embeddings = google_embeddings.embed_documents(batch)
                text_embeddings.extend(batch_embeddings)

                print(
                    f"Batch {batch_number} completed "
                    f"({len(text_embeddings)} embeddings total)"
                )

                break

            except Exception as e:
                retries += 1

                print(f"Error in batch {batch_number}: {e}")

                if retries < max_retries:
                    wait_time = 15 * retries
                    print(f"Retrying after {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print(f"Batch {batch_number} failed after {max_retries} attempts")
                    raise

        if i + batch_size < len(all_texts):
            print(f"Waiting {sleep_between_batches} seconds...")
            time.sleep(sleep_between_batches)

    print("Embedding generation completed")
    print(f"Total embeddings created: {len(text_embeddings)}")

    return all_texts, text_embeddings


# -----------------------------
# 5. Build and save FAISS index
# -----------------------------

def build_faiss_index():
    texts = load_and_split_documents()

    all_texts, text_embeddings = create_embeddings_in_batches(texts)

    text_embedding_pairs = list(zip(all_texts, text_embeddings))

    faiss_index = FAISS.from_embeddings(
        text_embedding_pairs,
        google_embeddings
    )

    faiss_index.save_local(str(FAISS_INDEX_PATH))

    print(f"FAISS index saved to {FAISS_INDEX_PATH}")

    return faiss_index


# -----------------------------
# 6. Load existing FAISS index
# -----------------------------

def load_faiss_index():
    faiss_index = FAISS.load_local(
        str(FAISS_INDEX_PATH),
        google_embeddings,
        allow_dangerous_deserialization=True
    )

    print(f"FAISS index loaded from {FAISS_INDEX_PATH}")

    return faiss_index

