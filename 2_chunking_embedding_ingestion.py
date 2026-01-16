#################################################################################################################################################################
###############################   1.  IMPORTING MODULES AND INITIALIZING VARIABLES   ############################################################################
#################################################################################################################################################################

from dotenv import load_dotenv
import os
import json
import pandas as pd
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings  # ✅ Changed
from langchain_text_splitters import RecursiveCharacterTextSplitter
from uuid import uuid4
import shutil
import time

# Load environment variables
load_dotenv()

###############################   INITIALIZE EMBEDDINGS MODEL  #################################################################################################

# ✅ Use a local Hugging Face model instead of Ollama
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

###############################   DELETE CHROMA DB IF EXISTS AND INITIALIZE   ##################################################################################

if os.path.exists(os.getenv("DATABASE_LOCATION")):
    shutil.rmtree(os.getenv("DATABASE_LOCATION"))

vector_store = Chroma(
    collection_name=os.getenv("COLLECTION_NAME"),
    embedding_function=embeddings,
    persist_directory=os.getenv("DATABASE_LOCATION"),
)

###############################   INITIALIZE TEXT SPLITTER   ###################################################################################################

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

#################################################################################################################################################################
###############################   2.  PROCESSING SCRAPED TEXT FILE   ############################################################################################
#################################################################################################################################################################

def process_scraped_text(file_path):
    """
    Reads a scraped text file (not JSON) and returns its full content.
    Handles empty files gracefully.
    """
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return ""

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        print(f"⚠️ File is empty: {file_path}")
        return ""

    return content

# Read plain text file
file_path = os.path.join(os.getenv("DATASET_STORAGE_FOLDER"), "scraped_1.txt")
file_content = process_scraped_text(file_path)

if not file_content:
    print("🚫 No content found to process. Exiting.")
    exit()

#################################################################################################################################################################
###############################   3.  CHUNKING, EMBEDDING, AND INGESTION   ######################################################################################
#################################################################################################################################################################

# Use a placeholder metadata since Jina scraped text doesn’t include JSON metadata
source_url = "https://r.jina.ai/scraped_1.txt"

print(f"🧩 Splitting text into chunks for embedding...")
texts = text_splitter.create_documents(
    [file_content],
    metadatas=[{"source": source_url, "title": "Scraped Web Page"}]
)

uuids = [str(uuid4()) for _ in range(len(texts))]

print(f"💾 Adding {len(texts)} chunks to Chroma vector store...")
vector_store.add_documents(documents=texts, ids=uuids)

print("✅ Ingestion complete! Data has been stored in your Chroma DB.")
