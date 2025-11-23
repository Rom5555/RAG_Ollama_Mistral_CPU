import streamlit as st
import requests

st.set_page_config(page_title="RAG Local", page_icon="🤖", layout="wide")

API_BASE_URL = "http://localhost:8000"

# --- SIDEBAR : GESTION DES FICHIERS ---
with st.sidebar:
    st.header("📂 Documents")
    st.info("Chargez vos PDF ici pour alimenter le cerveau du robot.")
    
    # Widget d'upload (Drag & Drop)
    uploaded_files = st.file_uploader(
        "Choisissez des fichiers PDF", 
        type="pdf", 
        accept_multiple_files=True
    )
    
    # Bouton pour déclencher l'envoi
    if uploaded_files and st.button("🧠 Analyser les documents"):
        with st.spinner("Envoi et indexation en cours (patience sur CPU)..."):
            try:
                # Préparation des fichiers pour l'envoi API
                files_payload = [
                    ("files", (file.name, file.getvalue(), file.type)) 
                    for file in uploaded_files
                ]
                
                response = requests.post(f"{API_BASE_URL}/upload", files=files_payload)
                
                if response.status_code == 200:
                    st.success("✅ Indexation terminée ! Vous pouvez discuter.")
                    # On vide l'historique de chat car le contexte a changé
                    st.session_state.messages = []
                else:
                    st.error(f"Erreur: {response.text}")
            except Exception as e:
                st.error(f"Erreur de connexion : {e}")

    st.markdown("---")
    st.write("Le système tourne sur **WSL/CPU**.")

# --- ZONE PRINCIPALE : CHAT ---
st.title("🤖 Chatbot RAG Local")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Affichage historique
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input utilisateur
if prompt := st.chat_input("Posez votre question sur les PDF..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        
        try:
            with requests.post(f"{API_BASE_URL}/chat", json={"query": prompt}, stream=True) as r:
                if r.status_code == 200:
                    for chunk in r.iter_content(chunk_size=1024, decode_unicode=True):
                        if chunk:
                            full_response += chunk
                            response_placeholder.markdown(full_response + "▌")
                    response_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                elif r.status_code == 400:
                    st.warning("⚠️ L'index est vide. Veuillez uploader un PDF dans le menu à gauche.")
                else:
                    st.error(f"Erreur API : {r.status_code}")
        except requests.exceptions.ConnectionError:
            st.error("❌ Backend inaccessible. Vérifiez le terminal API.")