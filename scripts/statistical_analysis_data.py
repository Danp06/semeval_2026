# Script de análisis exploratorio de AmbiStory: paso 1 (estadísticas, subset limpio y gráficos)
import json
import os
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np

# -------- Rutas y carga de datos --------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE, "data", "raw", "train.json")
DEV_PATH   = os.path.join(BASE, "data", "raw", "dev.json")
ANALYSIS_DIR = os.path.join(BASE, "data", "analysis")
PROCESSED_DIR = os.path.join(BASE, "data", "processed")

# Crear carpetas de análisis y processed si no existen
os.makedirs(ANALYSIS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

train = json.load(open(TRAIN_PATH))
dev   = json.load(open(DEV_PATH))

data = {**train, **dev}  # 2868 ejemplos totales
print(f"Total ejemplos analizados: {len(data)}\n")

# -------- 1. Distribución básica ending --------
has_ending = sum(1 for s in data.values() if s.get("ending", "").strip() != "")
no_ending  = len(data) - has_ending

print("1. Presencia de ending".center(60, "="))
print(f"Con ending    : {has_ending:4d}  ({has_ending/len(data)*100:5.2f}%)")
print(f"Sin ending    : {no_ending:4d}  ({no_ending/len(data)*100:5.2f}%)")
print(f"El subconjunto realmente ambiguo representa aproximadamente {no_ending/len(data)*100:.1f}% del dataset\n")

# -------- 2. Homónimos más frecuentes --------
homonyms = Counter(s["homonym"] for s in data.values())
print("2. Homónimos más frecuentes".center(60, "-"))
for h, c in homonyms.most_common(15):
    print(f"{h:15} → {c:4d} ejemplos")

# -------- 3. Distribución global de scores humanos --------
all_scores = []
for s in data.values():
    all_scores.extend(s["choices"])

print(f"\n3. Distribución global de anotaciones humanas (n={len(all_scores)})")
c = Counter(all_scores)
for v in range(1,6):
    print(f"  Score {v}: {c[v]:5d}  ({c[v]/len(all_scores)*100:5.2f}%)")

# -------- 4. Varianza humana por tipo de ejemplo --------
def stats(scores):
    return np.mean(scores), np.std(scores)

print("\n4. Varianza humana según presencia de ending".center(70, "-"))
with_ending_mean, with_ending_std = stats([s["average"] for s in data.values() if s.get("ending", "").strip()])
without_mean, without_std         = stats([s["average"] for s in data.values() if not s.get("ending", "").strip()])

print(f"Con ending    → promedio: {with_ending_mean:.3f}  |  std global: {with_ending_std:.3f}")
print(f"Sin ending    → promedio: {without_mean:.3f}  |  std global: {without_std:.3f}")

# -------- 5. Creación subdataset limpio (AmbiStory-NoEnding) --------
no_ending_ids = [idx for idx, s in data.items() if not s.get("ending", "").strip()]
print(f"\n5. Subconjunto limpio creado:")
print(f"   AmbiStory-NoEnding contiene {len(no_ending_ids)} ejemplos")
print(f"   IDs guardados en data/analysis/ambistory_no_ending_ids.txt")

ids_path = os.path.join(ANALYSIS_DIR, "ambistory_no_ending_ids.txt")
with open(ids_path, "w") as f:
    f.write("\n".join(no_ending_ids))

# -------- 6. Guardar versión limpia para experiments --------
clean_data = {k: v for k, v in data.items() if k in no_ending_ids}
clean_path = os.path.join(PROCESSED_DIR, "ambistory_no_ending.json")
json.dump(clean_data, open(clean_path, "w"), indent=2, ensure_ascii=False)
print("   Dataset limpio guardado como data/processed/ambistory_no_ending.json")

# -------- 7. Gráficos exploratorios --------
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.bar(["Con ending", "Sin ending"], [has_ending, no_ending], color=["#66c2a5", "#fc8d62"])
plt.title("Presencia de ending")
plt.ylabel("Número de ejemplos")

plt.subplot(1,3,2)
plt.hist(all_scores, bins=range(1,7), rwidth=0.8, align="left", color="#8da0cb")
plt.title("Distribución global de scores humanos")
plt.xticks(range(1,6))

plt.subplot(1,3,3)
means_with = [s["average"] for s in data.values() if s.get("ending", "").strip()]
means_without = [s["average"] for s in data.values() if not s.get("ending", "").strip()]
plt.hist(means_with, alpha=0.7, label="Con ending", bins=20, color="#66c2a5")
plt.hist(means_without, alpha=0.7, label="Sin ending", bins=20, color="#fc8d62")
plt.title("Distribución de promedios humanos")
plt.legend()

plt.tight_layout()
fig_path = os.path.join(ANALYSIS_DIR, "ambistory_analysis.png")
plt.savefig(fig_path, dpi=200)
print("   Gráficos guardados como data/analysis/ambistory_analysis.png")

print("\nFIN DEL ANÁLISIS PASO 1")
print("Incluye:")
print("   - Estadísticas básicas del dataset AmbiStory")
print("   - Archivo con IDs de subset limpio AmbiStory-NoEnding")
print("   - Gráficos comparativos para incluir en futuros artículos o informes")