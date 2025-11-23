#!/bin/bash

# 1. Lancer le serveur Ollama en arrière-plan
/bin/ollama serve &

# Récupérer l'ID du processus pour l'attendre à la fin
pid=$!

# 2. Attendre que le serveur soit prêt (Ollama met 5s à être joignable)
# On ne peut pas utiliser curl, donc on attend simplement que le serveur soit prêt.
echo "🔴 En attente de 10 secondes pour le démarrage d'Ollama..."
sleep 10
echo "🟢 Continuer l'initialisation..."

# 3. Vérifier et Puller le modèle de chat (Mistral)
if ! ollama list | grep -q "mistral"; then
    echo "⬇️  Téléchargement de Mistral (cela peut prendre du temps)..."
    ollama pull mistral
else
    echo "✅ Mistral est déjà présent."
fi

# 4. Vérifier et Puller le modèle d'embedding (Nomic)
if ! ollama list | grep -q "nomic-embed-text"; then
    echo "⬇️  Téléchargement de Nomic Embed..."
    ollama pull nomic-embed-text
else
    echo "✅ Nomic Embed est déjà présent."
fi

# 5. Garder le conteneur actif
wait $pid