import os
import sys
import shutil
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# --- PARAMÈTRES ---
DOCS_DIR = "./data"
STORAGE_DIR = "./storage"
MODEL_NAME = "mistral"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 512

def init_settings():
    print(f"⚙️  Config: {MODEL_NAME} + {EMBED_MODEL}...")
    Settings.llm = Ollama(model=MODEL_NAME, request_timeout=300.0, temperature=0.1)
    Settings.embed_model = OllamaEmbedding(model_name=EMBED_MODEL, base_url="http://localhost:11434")
    Settings.node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=50)

def get_index():
    if os.path.exists(STORAGE_DIR):
        print("💾 Chargement de l'index...")
        storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
        return load_index_from_storage(storage_context)
    else:
        print("📂 Création de l'index (lecture PDF)...")
        if not os.path.exists(DOCS_DIR):
            os.makedirs(DOCS_DIR)
            print(f"❌ Créez le dossier '{DOCS_DIR}' et mettez votre PDF dedans.")
            sys.exit()
        
        documents = SimpleDirectoryReader(DOCS_DIR).load_data()
        index = VectorStoreIndex.from_documents(documents, show_progress=True)
        index.storage_context.persist(persist_dir=STORAGE_DIR)
        print("✅ Index sauvegardé !")
        return index

def main():
    init_settings()
    index = get_index()

    # similarity_top_k=2 : On récupère les 2 morceaux les plus pertinents
    chat_engine = index.as_chat_engine(
        chat_mode="context",
        similarity_top_k=2, 
        system_prompt="Tu es un assistant précis. Réponds en français en utilisant uniquement le contexte."
    )

    print("\n🔎 Mode Sources activé. (Tapez 'exit' pour quitter)")
    
    while True:
        q = input("\n❓ Question : ")
        if q.lower() in ["exit", "quit"]: break
        
        print("🤖 Réponse : ", end="", flush=True)
        
        # 1. On récupère la réponse en streaming
        response = chat_engine.stream_chat(q)
        
        # 2. On affiche le texte au fur et à mesure
        for token in response.response_gen:
            print(token, end="", flush=True)
        print() # Saut de ligne
        
        # 3. --- AFFICHAGE DES SOURCES ---
        print("\n   --- 📄 Sources utilisées ---")
        # On parcourt les noeuds (chunks) utilisés pour cette réponse
        for idx, node in enumerate(response.source_nodes):
            # Récupération des métadonnées (page, fichier)
            meta = node.node.metadata
            page = meta.get('page_label', 'N/A')
            file_name = meta.get('file_name', 'Inconnu')
            score = node.score if node.score else 0.0
            content = node.node.get_content().replace("\n", " ")
            
            print(f"   [{idx+1}] Fichier: {file_name} (Page {page}) | Confiance: {score:.2f}")
            print(f"       Extrait: \"{content[:150]}...\"") # On affiche les 150 premiers caractères
            print("")

if __name__ == "__main__":
    main()
