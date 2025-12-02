# Script breve para chequear leakage real y un prototipo simple de clasificador automático
import json
import os
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
import numpy as np

def load_json_data(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# Cargo los datos de train y dev por separado
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw_dir = os.path.join(base_dir, "data", "raw")
dev_path = os.path.join(raw_dir, "dev.json")
train_path = os.path.join(raw_dir, "train.json")

dev_data = load_json_data(dev_path) if os.path.exists(dev_path) else {}
train_data = load_json_data(train_path) if os.path.exists(train_path) else {}

if not dev_data and not train_data:
    raise RuntimeError("No se encontraron datos en train.json ni dev.json.")

print(f"Dev: {len(dev_data)} ejemplos, Train: {len(train_data)} ejemplos.")

# Paso 1: Calcula porcentaje de leakage real en dev y train por separado
def compute_leakage(data, label):
    leakage_count = 0
    total = len(data)
    for idx, sample in data.items():
        if sample.get("ending"):
            # Comparamos ending y example_sentence usando TF-IDF básico
            vectorizer = TfidfVectorizer()
            ending = sample.get("ending", "")
            example_sentence = sample.get("example_sentence", "")
            if ending.strip() and example_sentence.strip():
                vecs = vectorizer.fit_transform([ending, example_sentence])
                sim = (vecs[0] @ vecs[1].T).toarray()[0][0]
                if sim > 0.3:  # Umbral empírico, se puede ajustar
                    leakage_count += 1
    perc = (leakage_count / total * 100) if total > 0 else 0
    print(f"Porcentaje de leakage en {label}: {perc:.1f}%")

compute_leakage(train_data, label="train")
compute_leakage(dev_data, label="dev")

# Paso 2: Prototipo de clasificador automático. Se entrena en train, evalúa en dev.
# Las features son TF-IDF del ending + example_sentence

def prepare_Xy(data):
    X, y = [], []
    for sample in data.values():
        ending = sample.get("ending", "")
        example_sentence = sample.get("example_sentence", "")
        judged_meaning = sample.get("judged_meaning", "")
        text = f"{ending} {example_sentence}"
        X.append(text)
        y.append(1 if "concrete" in judged_meaning.lower() else 0)
    return X, y

X_train, y_train = prepare_Xy(train_data)
X_dev, y_dev = prepare_Xy(dev_data)

# Chequear si hay al menos dos clases en train (requisito de LogisticRegression)
unique_classes = np.unique(y_train)
if len(unique_classes) < 2:
    print("Advertencia: solo se encontró una clase en los datos de entrenamiento. No se puede entrenar el clasificador automático.")
    print(f"Clases presentes en train: {unique_classes}")
else:
    vectorizer = TfidfVectorizer(max_features=100)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_dev_vec = vectorizer.transform(X_dev)
    clf = LogisticRegression().fit(X_train_vec, y_train)
    dev_preds = clf.predict(X_dev_vec)
    print(f"Accuracy del clasificador automático (train a dev): {accuracy_score(y_dev, dev_preds):.3f}")

# Si se quisiera puntuar: score 5 si la predicción del clasificador automático coincide con el meaning humano, 1 en caso contrario.
# Esto permite escalar a muchos ejemplos sin depender de un diccionario hecho a mano.