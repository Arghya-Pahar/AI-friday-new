# ingestion.py
import os
import json
import getpass
from typing import List
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

if "GROQ_API_KEY" not in os.environ:
    os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your Groq API key: ")


class IngestionPipeline:
    def __init__(self, json_path: str):
        self.json_path = json_path
        self.rawdocs: List[Document] = []
        self.vector_store = None
        self.model = None

    def load_documents(self):
        with open(self.json_path, "r") as f:
            history_logs = json.load(f)

        for log in history_logs:
            parts_used = log.get("parts_used")

            if not isinstance(parts_used, list) or len(parts_used) == 0:
                parts_used = ["none"]

            content = (
                f"Machine ID: {log.get('machine_id', '')} "
                f"Problem: {log.get('problem_occurred', '')} "
                f"Action Taken: {log.get('action', '')} "
                f"Parts Used: {', '.join(parts_used)}"
            )

            self.rawdocs.append(
                Document(
                    page_content=content.lower(),
                    metadata={
                        "parent_id": log.get("log_id", ""),
                        "machine_id": log.get("machine_id", ""),
                        "downtime": log.get("downtime_hours", ""),
                        "parts_used": parts_used,
                    },
                )
            )

        return self.rawdocs

    def build_vector_store(self):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", ".", " ", ""],
        )

        split_docs = text_splitter.split_documents(self.rawdocs)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2"
        )

        self.vector_store = Chroma(
            collection_name="maintenance_logs",
            embedding_function=embeddings,
            persist_directory="./chroma_langchain_db",
        )

        collection = self.vector_store.get()
        if len(collection["ids"]) == 0:
            self.vector_store.add_documents(split_docs)

        return self.vector_store
    
class GetModel:
    def __init__(self):
        self.model=None
    def load_model(self):
        self.model = ChatGroq(
            model="qwen/qwen3-32b",
            temperature=0,
            max_tokens=None,
            reasoning_format="parsed",
            timeout=None,
            max_retries=2,
        )
        return self.model