import os
import shutil
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.responses import StreamingResponse
from llama_index.core import (
    VectorStoreIndex, SimpleDirectoryReader, StorageContext, 
    load_index_from_storage, Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# --- CONFIGURATION ---
DOCS_DIR = "./data"
STORAGE_DIR = "./storage"
MODEL_NAME = "phi3"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 512

app = FastAPI(title="RAG API Ollama")

# Variable globale
chat_engine = None

class QueryRequest(BaseModel):
    query: str

def init_settings():
    Settings.llm = Ollama(model=MODEL_NAME, request_timeout=300.0, temperature=0.1)
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url="http://localhost:11434")
    Settings.node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=50)

def rebuild_index():
    """Fonction qui force la reconstruction de l'index"""
    global chat_engine
    print("🔄 Reconstruction de l'index demandée...")
    
    # 1. On supprime l'ancien index s'il existe pour repartir de zéro
    if os.path.exists(STORAGE_DIR):
        shutil.rmtree(STORAGE_DIR)

    # 2. On vérifie s'il y a des documents
    if not os.path.exists(DOCS_DIR) or not os.listdir(DOCS_DIR):
        print("⚠️ Aucun document trouvé.")
        chat_engine = None # Plus de moteur si pas de docs
        return

    # 3. Chargement et Indexation
    print("📂 Lecture des documents...")
    documents = SimpleDirectoryReader(DOCS_DIR).load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=STORAGE_DIR)
    
    # 4. Rechargement du moteur
    chat_engine = index.as_chat_engine(
        chat_mode="context",
        similarity_top_k=2,
        system_prompt="Tu es un assistant précis. Réponds en français via le contexte fourni."
    )
    print("✅ Index reconstruit et moteur prêt !")

@app.on_event("startup")
async def startup_event():
    init_settings()
    # Au démarrage, on essaie de charger l'existant, sinon on reconstruit
    if os.path.exists(STORAGE_DIR):
        print("💾 Chargement de l'index existant...")
        storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
        index = load_index_from_storage(storage_context)
        global chat_engine
        chat_engine = index.as_chat_engine(chat_mode="context", similarity_top_k=2)
    else:
        rebuild_index()

# --- NOUVEL ENDPOINT : UPLOAD ---
@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """Reçoit des fichiers, les sauvegarde et relance l'indexation"""
    
    # 1. Nettoyage du dossier data (Optionnel : gardez ou supprimez selon votre besoin)
    # Ici, on vide le dossier pour ne garder QUE les nouveaux fichiers
    if os.path.exists(DOCS_DIR):
        shutil.rmtree(DOCS_DIR)
    os.makedirs(DOCS_DIR)

    # 2. Sauvegarde des fichiers reçus
    saved_filenames = []
    for file in files:
        file_path = os.path.join(DOCS_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_filenames.append(file.filename)
    
    # 3. On lance la reconstruction (C'est bloquant, mais sûr)
    try:
        rebuild_index()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"message": "Succès", "files": saved_filenames}

@app.post("/chat")
async def chat_endpoint(request: QueryRequest):
    if not chat_engine:
        raise HTTPException(status_code=400, detail="L'index est vide. Veuillez uploader un document.")
    
    def event_generator():
        response_stream = chat_engine.stream_chat(request.query)
        for token in response_stream.response_gen:
            yield token
        
        # Sources
        sources_text = "\n\n---\n**📄 Sources :**\n"
        for node in response_stream.source_nodes:
            file = node.node.metadata.get('file_name', 'N/A')
            page = node.node.metadata.get('page_label', '?')
            sources_text += f"- *{file}* (p.{page})\n"
        yield sources_text

    return StreamingResponse(event_generator(), media_type="text/plain")