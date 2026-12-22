# ✋ Sign Language Classifier — CNN Sign Language Alphabet

Application Streamlit qui reconnaît les lettres de l'alphabet en langue des signes américaine à partir d'une image de main. Elle utilise un réseau de neurones convolutif (CNN) entraîné sur le dataset **Sign Language MNIST** (25 classes, images 28 × 28 en niveaux de gris ; les lettres J et Z sont exclues).

## Lancement local

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Application en ligne : https://sign-mnist-cnn.streamlit.app

## Déploiement sur Streamlit Community Cloud

1. Pousser `streamlit_app.py` et `requirements.txt` dans le dépôt.
2. Cliquer sur **Reboot** dans Streamlit Cloud.

Le premier démarrage est plus long : téléchargement des CSV (environ 38 Mo) puis entraînement du CNN sur processeur.
