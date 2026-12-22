# ============================================================
# SIGN LANGUAGE - CNN SIGN LANGUAGE ALPHABET CLASSIFIER
# Application Streamlit avec entraînement automatique
# ============================================================

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sign Language Classifier",
    page_icon="✋",
    layout="wide"
)

st.title("✋ CNN Sign Language Alphabet Classifier")

st.write(
    "Importe une image représentant un signe de la main "
    "pour identifier la lettre correspondante."
)

st.divider()

# URLs GitHub Raw
TRAIN_URL = (
    "https://raw.githubusercontent.com/AlexAlkhatib/"
    "sign-mnist-cnn/main/data/sign_mnist_train.csv"
)

TEST_URL = (
    "https://raw.githubusercontent.com/AlexAlkhatib/"
    "sign-mnist-cnn/main/data/sign_mnist_test.csv"
)

IMG_SIZE = 28
NUM_CLASSES = 25


# ============================================================
# 2. CORRESPONDANCE ENTRE LES CLASSES ET LES LETTRES
# ============================================================

LABELS = {
    0: "A",
    1: "B",
    2: "C",
    3: "D",
    4: "E",
    5: "F",
    6: "G",
    7: "H",
    8: "I",
    # J est exclue
    9: "K",
    10: "L",
    11: "M",
    12: "N",
    13: "O",
    14: "P",
    15: "Q",
    16: "R",
    17: "S",
    18: "T",
    19: "U",
    20: "V",
    21: "W",
    22: "X",
    23: "Y",
    # Z est exclue
}


# ============================================================
# 3. CHARGEMENT AUTOMATIQUE DES DONNÉES
# ============================================================

@st.cache_data
def load_data():

    train_df = pd.read_csv(TRAIN_URL)
    test_df = pd.read_csv(TEST_URL)

    return train_df, test_df


# ============================================================
# 4. PRÉPARATION DES DONNÉES
# ============================================================

def prepare_data(train_df, test_df):

    # Séparation des variables explicatives et des labels
    X_train = train_df.drop(columns=["label"]).values
    y_train = train_df["label"].values

    X_test = test_df.drop(columns=["label"]).values
    y_test = test_df["label"].values

    # Conversion des pixels
    X_train = X_train.astype("float32")
    X_test = X_test.astype("float32")

    # Mise en forme pour le CNN
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    # Vérification des classes
    if (
        np.min(y_train) < 0
        or np.max(y_train) >= NUM_CLASSES
        or np.min(y_test) < 0
        or np.max(y_test) >= NUM_CLASSES
    ):
        raise ValueError(
            "Les labels doivent être compris entre 0 et 24."
        )

    return X_train, y_train, X_test, y_test


# ============================================================
# 5. CRÉATION DU CNN
# ============================================================

def build_model():

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(28, 28, 1)
        ),

        tf.keras.layers.Rescaling(1.0 / 255),

        tf.keras.layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        tf.keras.layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        tf.keras.layers.Conv2D(
            128,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 6. ENTRAÎNEMENT AUTOMATIQUE DU MODÈLE
# ============================================================

@st.cache_resource
def train_model(epochs, batch_size):

    train_df, test_df = load_data()

    X_train, y_train, X_test, y_test = prepare_data(
        train_df,
        test_df
    )

    model = build_model()

    # Arrêt anticipé pour limiter le surapprentissage
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    # Entraînement
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        shuffle=True,
        verbose=0
    )

    # Évaluation sur les données de test
    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    # Prédictions sur le jeu de test
    test_predictions = model.predict(
        X_test,
        verbose=0
    )

    y_pred = np.argmax(
        test_predictions,
        axis=1
    )

    return (
        model,
        history.history,
        test_accuracy,
        test_loss,
        y_test,
        y_pred,
        train_df,
        test_df
    )


# ============================================================
# 7. PRÉTRAITEMENT DES IMAGES
# ============================================================

def preprocess_image(image):

    # Correction de l'orientation
    image = ImageOps.exif_transpose(image)

    # Conversion en niveaux de gris
    image = image.convert("L")

    # Redimensionnement
    image = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    # Conversion NumPy
    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Format attendu par le CNN
    image_array = image_array.reshape(
        1, 28, 28, 1
    )

    # La normalisation est intégrée au modèle
    return image_array


# ============================================================
# 8. FONCTION DE PRÉDICTION
# ============================================================

def predict_sign(model, image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_class = int(
        np.argmax(predictions)
    )

    confidence = float(
        predictions[predicted_class]
    )

    top_indices = np.argsort(
        predictions
    )[-5:][::-1]

    top_results = pd.DataFrame({
        "Lettre": [
            LABELS[int(i)] for i in top_indices
        ],
        "Probabilité (%)": [
            float(predictions[i]) * 100
            for i in top_indices
        ]
    })

    return predicted_class, confidence, top_results


# ============================================================
# 9. MENU LATÉRAL
# ============================================================

st.sidebar.title("✋ Navigation")

page = st.sidebar.radio(
    "Choisir une page",
    [
        "Accueil",
        "Reconnaissance d'un signe",
        "Résultats du modèle",
        "À propos du projet"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("⚙️ Paramètres")

epochs = st.sidebar.slider(
    "Nombre d'époques",
    min_value=3,
    max_value=20,
    value=10
)

batch_size = st.sidebar.selectbox(
    "Taille du batch",
    [32, 64, 128],
    index=1
)

st.sidebar.caption(
    "Le CNN est construit et entraîné automatiquement. "
    "Aucun fichier modèle n'est à importer."
)


# ============================================================
# 10. CHARGEMENT ET ENTRAÎNEMENT
# ============================================================

try:

    with st.spinner(
        "Chargement des données et entraînement du CNN..."
    ):

        (
            model,
            history,
            test_accuracy,
            test_loss,
            y_test,
            y_pred,
            train_df,
            test_df
        ) = train_model(
            epochs,
            batch_size
        )

    st.sidebar.success("Modèle entraîné et prêt !")

except Exception as e:

    st.error(
        f"Impossible de charger ou d'entraîner le modèle : {e}"
    )

    st.info(
        "Vérifie que les deux fichiers CSV sont accessibles "
        "sur GitHub et que les dépendances sont installées."
    )

    st.stop()


# ============================================================
# 11. PAGE ACCUEIL
# ============================================================

if page == "Accueil":

    st.header("Bienvenue dans Sign Language Classifier !")

    st.write("""
    Cette application utilise un réseau de neurones
    convolutif (CNN) pour reconnaître les lettres de
    l'alphabet en langue des signes américaine.

    Le modèle est entraîné automatiquement à partir
    du dataset Sign Language MNIST.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre de classes",
        "25"
    )

    col2.metric(
        "Architecture",
        "CNN"
    )

    col3.metric(
        "Accuracy test",
        f"{test_accuracy * 100:.2f} %"
    )

    st.success(
        "Le modèle est prêt ! Tu peux importer une image "
        "pour reconnaître un signe."
    )

    st.subheader("Lettres reconnues")

    st.write(
        " ".join(LABELS.values())
    )

    st.info(
        "Les lettres J et Z ne sont pas incluses dans "
        "le dataset Sign Language MNIST."
    )


# ============================================================
# 12. PAGE RECONNAISSANCE
# ============================================================

elif page == "Reconnaissance d'un signe":

    st.header("🔍 Reconnaissance d'un signe")

    uploaded_image = st.file_uploader(
        "Importer une image de signe de la main",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        try:

            image = Image.open(
                uploaded_image
            ).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Image importée")

                st.image(
                    image,
                    caption="Image à analyser",
                    width=250
                )

            with col2:

                st.subheader("Prédiction")

                if st.button(
                    "✋ Identifier le signe",
                    type="primary"
                ):

                    with st.spinner(
                        "Analyse de l'image..."
                    ):

                        (
                            predicted_class,
                            confidence,
                            top_results
                        ) = predict_sign(
                            model,
                            image
                        )

                    predicted_letter = LABELS[
                        predicted_class
                    ]

                    st.success(
                        f"Lettre reconnue : {predicted_letter}"
                    )

                    st.metric(
                        "Niveau de confiance",
                        f"{confidence * 100:.2f} %"
                    )

                    st.progress(
                        confidence
                    )

                    st.subheader(
                        "📊 Top 5 des prédictions"
                    )

                    st.dataframe(
                        top_results,
                        use_container_width=True,
                        hide_index=True
                    )

                    fig, ax = plt.subplots(
                        figsize=(8, 4)
                    )

                    ax.barh(
                        top_results["Lettre"][::-1],
                        top_results["Probabilité (%)"][::-1]
                    )

                    ax.set_xlabel("Probabilité (%)")
                    ax.set_ylabel("Lettre")
                    ax.set_title(
                        "Les 5 lettres les plus probables"
                    )

                    st.pyplot(fig)
                    plt.close(fig)

        except Exception as e:

            st.error(
                f"Erreur pendant la prédiction : {e}"
            )

    else:

        st.info(
            "Importe une image pour commencer la reconnaissance."
        )


# ============================================================
# 13. PAGE RÉSULTATS DU MODÈLE
# ============================================================

elif page == "Résultats du modèle":

    st.header("📈 Performance du CNN")

    col1, col2 = st.columns(2)

    col1.metric(
        "Accuracy sur le test",
        f"{test_accuracy * 100:.2f} %"
    )

    col2.metric(
        "Loss sur le test",
        f"{test_loss:.4f}"
    )

    # Accuracy
    st.subheader("Évolution de l'accuracy")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        history["accuracy"],
        label="Entraînement"
    )

    ax.plot(
        history["val_accuracy"],
        label="Validation"
    )

    ax.set_xlabel("Époque")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy du CNN")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # Loss
    st.subheader("Évolution de la loss")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        history["loss"],
        label="Entraînement"
    )

    ax.plot(
        history["val_loss"],
        label="Validation"
    )

    ax.set_xlabel("Époque")
    ax.set_ylabel("Loss")
    ax.set_title("Loss du CNN")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # Quelques prédictions du jeu de test
    st.subheader("Exemples de prédictions sur le jeu de test")

    results_df = pd.DataFrame({
        "Vraie lettre": [
            LABELS[int(x)] for x in y_test[:20]
        ],
        "Lettre prédite": [
            LABELS[int(x)] for x in y_pred[:20]
        ],
        "Résultat": [
            "Correct" if a == b else "Incorrect"
            for a, b in zip(y_test[:20], y_pred[:20])
        ]
    })

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 14. PAGE À PROPOS
# ============================================================

elif page == "À propos du projet":

    st.header("📚 À propos du projet")

    st.write("""
    Cette application utilise le dataset Sign Language MNIST
    pour reconnaître les lettres de l'alphabet américain
    en langue des signes.

    Le réseau de neurones convolutif apprend à partir
    d'images de mains représentées en niveaux de gris.
    """)

    st.subheader("Caractéristiques du projet")

    st.write("""
    - Dataset : Sign Language MNIST
    - Architecture : CNN
    - Taille des images : 28 × 28 pixels
    - Nombre de classes : 25
    - Couleurs : niveaux de gris
    - Normalisation : intégrée au modèle
    - Optimiseur : Adam
    - Fonction de perte : Sparse Categorical Crossentropy
    - Lettres exclues : J et Z
    """)

    st.subheader("Sources des données")

    st.markdown(
        f"- [Dataset d'entraînement]({TRAIN_URL})"
    )

    st.markdown(
        f"- [Dataset de test]({TEST_URL})"
    )

    st.info(
        "Le modèle est une démonstration de classification. "
        "Il ne remplace pas un système professionnel de "
        "reconnaissance de la langue des signes."
    )