### %%
# ============================================================================
# Notebook para ensambles con MLflow avanzado
# ============================================================================
# Múltiples estrategias, hyperparameter tuning, model logging

# ============================================================================
# Celda 1: Instalar dependencias
# ============================================================================
#!pip install -q mlflow scipy tqdm optuna cloudpickle

print("Dependencias instaladas")

### %%
# ============================================================================
# Celda 2: Instalar y arrancar Ollama
# ============================================================================
print("Instalando Ollama...")
#!curl -fsSL https://ollama.com/install.sh | sh


### %%
# Iniciar Ollama en background
print("\nIniciando servidor Ollama...")
import subprocess
import time
import requests

# Usando nohup
#!nohup ollama serve > /tmp/ollama.log 2>&1 &

time.sleep(15)

# Verificar que está corriendo
max_attempts = 5
for attempt in range(max_attempts):
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        print("Ollama está corriendo correctamente")
        print(f"API disponible en: http://localhost:11434")
        break
    except Exception as e:
        if attempt < max_attempts - 1:
            print(f"Intento {attempt + 1}/{max_attempts}... esperando")
            time.sleep(5)
        else:
            print(f"Error iniciando Ollama: {e}")
            print("\nLog de Ollama:")
            #!cat /tmp/ollama.log

### %%
# ============================================================================
# Celda 3: Descargar modelos
# ============================================================================
MODELOS = [
    "llama3.1:70b",
    "qwen2.5:32b",
    "gemma2:27b",
    "mixtral:8x7b",
    "llama3.1:8b",
    "qwen2.5:7b",
    "gemma2:9b",
    "mistral:7b",
    "qwen2.5:14b"
]

print("Descargando modelos (esto puede tardar 10-30 min)...")
print(f"Total de modelos: {len(MODELOS)}\n")

import time
start_download = time.time()

for idx, model in enumerate(MODELOS, 1):
    print(f"{'='*60}")
    print(f"Descargando [{idx}/{len(MODELOS)}]: {model}")
    print(f"{'='*60}")

    model_start = time.time()
    #!ollama pull {model}
    model_elapsed = time.time() - model_start

    print(f"{model} descargado en {model_elapsed/60:.1f} minutos\n")

total_elapsed = time.time() - start_download
print(f"{'='*60}")
print(f"Todos los modelos descargados")
print(f"Tiempo total: {total_elapsed/60:.1f} minutos")
print(f"{'='*60}\n")

### %%
# Verificar modelos instalados
print("Modelos disponibles:")
#!ollama list

### %%
# ============================================================================
# Celda 2: Configurar MLflow y estructura (con validación)
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

import os
import mlflow
import json
import shutil
from datetime import datetime
import time

BASE_DIR = "/content/drive/MyDrive/Retos IA/SemEval_2026"
MLFLOW_DIR = f"{BASE_DIR}/mlruns"
DATA_DIR = f"{BASE_DIR}/data"
SCRIPTS_DIR = f"{BASE_DIR}/scripts"
PREDICTIONS_DIR = f"{DATA_DIR}/predictions"
CHECKPOINT_DIR = f"{PREDICTIONS_DIR}/checkpoints"
MODELS_DIR = f"{BASE_DIR}/models"

for dir_path in [MLFLOW_DIR, f"{DATA_DIR}/raw", PREDICTIONS_DIR,
                 CHECKPOINT_DIR, SCRIPTS_DIR, MODELS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

mlflow.set_tracking_uri(f"file://{MLFLOW_DIR}")
mlflow.set_experiment("wsd-zero-shot-ensemble")

def validate_mlflow_setup():
    """Valida que MLflow puede escribir en el directorio"""
    try:
        with mlflow.start_run(run_name="validation_test") as run:
            mlflow.log_param("test", "validation")
            mlflow.log_metric("test_metric", 1.0)
            run_dir_raw = run.info.artifact_uri
            run_dir = run_dir_raw.replace("file://", "").replace("/artifacts", "")

        time.sleep(1)

        if os.path.exists(run_dir):
            print("MLflow está guardando correctamente en Google Drive")
            shutil.rmtree(run_dir, ignore_errors=True)
            return True
        else:
            print("Advertencia: No se pudo verificar el directorio de MLflow. La ruta esperada era:")
            print(f"   {run_dir}")
            return False
    except Exception as e:
        print(f"Error validando MLflow: {e}")
        return False

validate_mlflow_setup()

print(f"Tracking URI: {MLFLOW_DIR}")
print(f"Experimento: wsd-zero-shot-ensemble")
print(f"\nSube tus archivos a:")
print(f"   - dev.json → {DATA_DIR}/raw/")
print(f"   - solution.jsonl → {DATA_DIR}/raw/")

### %%
import sys
sys.path.insert(0, SCRIPTS_DIR)
from scoring import evaluate

print("Scripts de evaluación configurados")

### %%
# ============================================================================
# Celda 4: Funciones core y estrategias de ensemble
# ============================================================================
import numpy as np
import requests
import time
from tqdm import tqdm
from datetime import datetime
from collections import Counter
import pickle

def load_progress(model_name, checkpoint_dir):
    safe_name = model_name.replace(':', '_').replace('/', '_')
    progress_file = f"{checkpoint_dir}/progress_{safe_name}.jsonl"
    predictions = {}

    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    predictions[data['id']] = data['prediction']
            print(f"Progreso cargado: {len(predictions)} ejemplos")
        except Exception as e:
            print(f"Error: {e}")
    return predictions

def save_progress(model_name, example_id, prediction, checkpoint_dir):
    safe_name = model_name.replace(':', '_').replace('/', '_')
    progress_file = f"{checkpoint_dir}/progress_{safe_name}.jsonl"

    try:
        with open(progress_file, 'a') as f:
            f.write(json.dumps({
                "id": example_id,
                "prediction": prediction,
                "timestamp": datetime.now().isoformat()
            }) + '\n')
        return True
    except:
        return False

def cleanup_checkpoints(models, checkpoint_dir):
    print("\nLimpiando checkpoints...")
    for model in models:
        safe_name = model.replace(':', '_').replace('/', '_')
        progress_file = f"{checkpoint_dir}/progress_{safe_name}.jsonl"
        if os.path.exists(progress_file):
            os.remove(progress_file)
            print(f"{os.path.basename(progress_file)}")

### %%
def prepare_prompt(sample, prompt_template):
    ending_part = ""
    if sample.get("ending", "").strip():
        ending_part = f"Ending: {sample['ending'].strip()}"

    return prompt_template.format(
        precontext=sample["precontext"],
        sentence=sample["sentence"],
        ending_part=ending_part,
        meaning=sample["judged_meaning"],
        example=sample["example_sentence"]
    )

def call_ollama(model, prompt, temperature=0.1, num_predict=10):
    max_retries = 2

    for attempt in range(max_retries):
        try:
            r = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": num_predict,
                        "num_ctx": 2048,
                    }
                },
                timeout=120
            )
            r.raise_for_status()
            resp = r.json()["response"].strip()

            for c in resp:
                if c in "12345":
                    return int(c)

            words = resp.split()[:3]
            for word in words:
                if word.strip(".,#!?") in ["1","2","3","4","5"]:
                    return int(word.strip(".,#!?"))

            return 3

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            return 3

    return 3

### %%
class EnsembleStrategy:

    @staticmethod
    def average(votes, weights=None):
        if weights:
            weighted_sum = sum(v * w for v, w in zip(votes, weights))
            return round(weighted_sum / sum(weights))
        return round(np.mean(votes))

    @staticmethod
    def majority_vote(votes, weights=None):
        if weights:
            weighted_votes = []
            for vote, weight in zip(votes, weights):
                weighted_votes.extend([vote] * int(weight * 10))
            vote_counts = Counter(weighted_votes)
        else:
            vote_counts = Counter(votes)

        return vote_counts.most_common(1)[0][0]

    @staticmethod
    def weighted_average(votes, weights):
        if not weights or len(votes) != len(weights):
            return EnsembleStrategy.average(votes)

        weighted_sum = sum(v * w for v, w in zip(votes, weights))
        return round(weighted_sum / sum(weights))

    @staticmethod
    def median(votes, weights=None):
        return int(np.median(votes))

    @staticmethod
    def confidence_weighted(votes, confidences):
        if not confidences or len(votes) != len(confidences):
            return EnsembleStrategy.average(votes)

        weighted_sum = sum(v * c for v, c in zip(votes, confidences))
        return round(weighted_sum / sum(confidences))

def combine_predictions(all_predictions, models, method="average", weights=None):
    strategy = EnsembleStrategy()
    final_predictions = []
    vote_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    disagreement_count = 0

    sample_ids = list(all_predictions[models[0]].keys())

    for idx in sample_ids:
        votes = [all_predictions[model][idx] for model in models]

        if method == "average":
            final_vote = strategy.average(votes, weights)
        elif method == "majority":
            final_vote = strategy.majority_vote(votes, weights)
        elif method == "weighted":
            final_vote = strategy.weighted_average(votes, weights)
        elif method == "median":
            final_vote = strategy.median(votes)
        else:
            final_vote = strategy.average(votes)

        final_vote = max(1, min(5, final_vote))
        vote_distribution[final_vote] += 1

        if len(set(votes)) > 1:
            disagreement_count += 1

        final_predictions.append({
            "id": idx,
            "prediction": final_vote,
            "individual_votes": votes
        })

    stats = {
        "vote_distribution": vote_distribution,
        "disagreement_rate": disagreement_count / len(sample_ids),
        "total_predictions": len(sample_ids)
    }

    return final_predictions, stats

### %%
class OllamaEnsembleModel(mlflow.pyfunc.PythonModel):

    def __init__(self, models, ensemble_method, weights=None, temperature=0.1, prompt_template=None):
        self.models = models
        self.ensemble_method = ensemble_method
        self.weights = weights
        self.temperature = temperature
        self.prompt_template = prompt_template

    def predict(self, context, model_input):
        predictions = []

        for idx, row in model_input.iterrows():
            sample = row.to_dict()
            prompt = prepare_prompt(sample, self.prompt_template)

            votes = []
            for model in self.models:
                vote = call_ollama(model, prompt, self.temperature)
                votes.append(vote)

            strategy = EnsembleStrategy()
            if self.ensemble_method == "average":
                final = strategy.average(votes, self.weights)
            elif self.ensemble_method == "majority":
                final = strategy.majority_vote(votes, self.weights)
            else:
                final = strategy.average(votes)

            predictions.append(max(1, min(5, final)))

        return predictions

print("Funciones y estrategias cargadas")

### %%
# ============================================================================
# Celda 5: Función principal de experimento
# ============================================================================
DEFAULT_PROMPT_TEMPLATE = """You are an expert in word sense disambiguation.

Story:
{precontext}

Ambiguous sentence: {sentence}
{ending_part}

Meaning to evaluate: "{meaning}"
Example of this meaning: "{example}"

Rate from 1 to 5 how plausible this meaning is in the full story (1 = impossible, 5 = perfect fit).
Answer ONLY with a number 1, 2, 3, 4 or 5. No explanation.

Rating:"""

def run_experiment(
    experiment_name,
    models,
    data_file="dev.json",
    reference_file="solution.jsonl",
    temperature=0.1,
    ensemble_method="average",
    weights=None,
    description="",
    log_model=True,
    prompt_template=DEFAULT_PROMPT_TEMPLATE
):
    with mlflow.start_run(run_name=experiment_name) as run:

        print("=" * 80)
        print(f"EXPERIMENTO: {experiment_name}")
        print(f"Run ID: {run.info.run_id}")
        print("=" * 80)

        cleanup_checkpoints(models, CHECKPOINT_DIR)

        mlflow.log_param("models", ",".join(models))
        mlflow.log_param("num_models", len(models))
        mlflow.log_param("temperature", temperature)
        mlflow.log_param("ensemble_method", ensemble_method)
        mlflow.log_param("data_file", data_file)
        mlflow.log_param("has_weights", weights is not None)
        mlflow.log_param("prompt_template", prompt_template[:80] + "..." if isinstance(prompt_template, str) and len(prompt_template) > 80 else prompt_template)
        if weights:
            mlflow.log_param("weights", ",".join(map(str, weights)))

        mlflow.set_tag("description", description)
        mlflow.set_tag("status", "running")
        mlflow.set_tag("timestamp", datetime.now().isoformat())

        data_path = f"{DATA_DIR}/raw/{data_file}"
        ref_path = f"{DATA_DIR}/raw/{reference_file}"
        output_path = f"{PREDICTIONS_DIR}/{experiment_name}_{run.info.run_id[:8]}.jsonl"

        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=5)
            mlflow.set_tag("ollama_status", "running")
        except:
            print("ERROR: Ollama no está corriendo")
            mlflow.set_tag("status", "failed_ollama")
            return None

        if not os.path.exists(data_path):
            print(f"ERROR: No se encuentra {data_path}")
            mlflow.set_tag("status", "failed_data")
            return None

        data = json.load(open(data_path))
        mlflow.log_param("num_examples", len(data))

        print(f"\nProcesando {len(data)} ejemplos")
        print(f"Modelos: {', '.join(models)}")
        print(f"Método ensemble: {ensemble_method}")
        if weights:
            print(f"Pesos: {weights}")
        print("=" * 80)

        start_time = time.time()
        all_predictions = {}

        for model_idx, model_name in enumerate(models):
            model_start = time.time()

            print(f"\n{'='*80}")
            print(f"MODELO {model_idx + 1}/{len(models)}: {model_name}")
            print(f"{'='*80}")

            existing_predictions = load_progress(model_name, CHECKPOINT_DIR)
            remaining = {idx: sample for idx, sample in data.items()
                        if idx not in existing_predictions}

            print(f"Completados: {len(existing_predictions)}/{len(data)}")
            print(f"Pendientes: {len(remaining)}")

            if not remaining:
                all_predictions[model_name] = existing_predictions
                mlflow.log_metric(f"model_{model_idx}_time_sec", 0)
                continue

            current_predictions = existing_predictions.copy()

            with tqdm(total=len(remaining), desc=f"{model_name[:20]}", ncols=100) as pbar:
                for idx, sample in remaining.items():
                    prompt = prepare_prompt(sample, prompt_template)
                    prediction = call_ollama(model_name, prompt, temperature)

                    current_predictions[idx] = prediction
                    save_progress(model_name, idx, prediction, CHECKPOINT_DIR)

                    pbar.set_postfix_str(f"ID:{idx} -> {prediction}")
                    pbar.update(1)

            all_predictions[model_name] = current_predictions

            model_elapsed = time.time() - model_start
            mlflow.log_metric(f"model_{model_idx}_time_sec", model_elapsed)
            mlflow.log_metric(f"model_{model_idx}_time_min", model_elapsed/60)

            vote_counts = Counter(current_predictions.values())
            for vote, count in vote_counts.items():
                mlflow.log_metric(f"model_{model_idx}_vote_{vote}", count)

            print(f"{model_name} completado en {model_elapsed/60:.1f} min\n")

        print(f"\n{'='*80}")
        print(f"COMBINANDO CON: {ensemble_method.upper()}")
        print(f"{'='*80}")

        final_predictions, stats = combine_predictions(
            all_predictions, models, ensemble_method, weights
        )

        mlflow.log_metric("disagreement_rate", stats["disagreement_rate"])
        for vote, count in stats["vote_distribution"].items():
            mlflow.log_metric(f"final_vote_{vote}_count", count)
            mlflow.log_metric(f"final_vote_{vote}_pct", count/stats["total_predictions"]*100)

        with open(output_path, "w") as f:
            for p in final_predictions:
                f.write(json.dumps({"id": p["id"], "prediction": p["prediction"]}) + "\n")

        total_elapsed = time.time() - start_time
        mlflow.log_metric("total_time_sec", total_elapsed)
        mlflow.log_metric("total_time_min", total_elapsed/60)
        mlflow.log_metric("examples_per_min", len(data)/(total_elapsed/60))

        print(f"\nTiempo total: {total_elapsed/60:.1f} minutos")
        print(f"Tasa de desacuerdo: {stats['disagreement_rate']*100:.1f}%")

        print(f"\n{'='*80}")
        print("EVALUANDO")
        print(f"{'='*80}")

        results = None
        if os.path.exists(ref_path):
            try:
                results = evaluate(ref_path, output_path)

                if results:
                    mlflow.log_metric("spearman", results["spearman"])
                    mlflow.log_metric("spearman_pvalue", results["spearman_pvalue"])
                    mlflow.log_metric("accuracy", results["accuracy"])

                    print(f"\nRESULTADOS:")
                    print(f"   Spearman: {results['spearman']:.4f}")
                    print(f"   Accuracy: {results['accuracy']:.4f}")
                    print(f"   p-value: {results['spearman_pvalue']:.6f}")

                    mlflow.set_tag("status", "completed")
                else:
                    mlflow.set_tag("status", "completed_no_eval")

            except Exception as e:
                print(f"Error: {e}")
                mlflow.set_tag("status", "completed_eval_error")

        mlflow.log_artifact(output_path, "predictions")

        if log_model:
            try:
                print("\nGuardando modelo...")

                ensemble_model = OllamaEnsembleModel(
                    models=models,
                    ensemble_method=ensemble_method,
                    weights=weights,
                    temperature=temperature,
                    prompt_template=prompt_template
                )

                from mlflow.models.signature import infer_signature
                import pandas as pd

                sample_df = pd.DataFrame([{
                    "precontext": "The old machine hummed in the corner of the workshop. Clara examined its dusty dials with a furrowed brow. She wondered if it could be brought back to life.",
                    "sentence": "The potential couldn't be measured.",
                    "ending": "She collected a battery reader and looked on earnestly, willing some life back into the old machine.",
                    "judged_meaning": "the difference in electrical charge between two points in a circuit expressed in volts",
                    "example_sentence": "The circuit has a high potential difference."
                }])

                signature = infer_signature(sample_df)

                mlflow.pyfunc.log_model(
                    artifact_path="model",
                    python_model=ensemble_model,
                    pip_requirements=["requests", "numpy", "scipy"],
                    signature=signature,
                    input_example=sample_df
                )

                print("Modelo guardado en MLflow")
                mlflow.set_tag("model_logged", "true")

            except Exception as e:
                print(f"Error guardando modelo: {e}")
                mlflow.set_tag("model_logged", "false")

        config = {
            "experiment_name": experiment_name,
            "run_id": run.info.run_id,
            "models": models,
            "ensemble_method": ensemble_method,
            "weights": weights,
            "temperature": temperature,
            "results": results,
            "timestamp": datetime.now().isoformat(),
            "prompt_template": prompt_template
        }

        config_path = f"{MODELS_DIR}/{experiment_name}_config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        mlflow.log_artifact(config_path, "config")

        print(f"\n{'='*80}")
        print("EXPERIMENTO COMPLETADO")
        print(f"{'='*80}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Predicciones: {output_path}")
        print(f"MLflow: {MLFLOW_DIR}")

        return {
            "run_id": run.info.run_id,
            "output_file": output_path,
            "results": results,
            "config": config
        }

print("Función de experimento lista")

### %%
# ============================================================================
# Celda 6: Suite de experimentos completa
# ============================================================================

print("\n" + "="*80)
print("INICIANDO SUITE DE EXPERIMENTOS")
print("="*80)

# ==================== Experimentos principales ====================

# Experimento 1: Modelos grandes con promedio simple
exp1 = run_experiment(
    experiment_name="exp1_large_avg",
    models=["llama3.1:70b", "qwen2.5:32b", "gemma2:27b", "mixtral:8x7b"],
    temperature=0.1,
    ensemble_method="average",
    description="4 modelos grandes con promedio simple",
    log_model=True
)


### %%

# Experimento 2: Modelos grandes con majority vote
exp2 = run_experiment(
    experiment_name="exp2_large_majority",
    models=["llama3.1:70b", "qwen2.5:32b", "gemma2:27b", "mixtral:8x7b"],
    temperature=0.1,
    ensemble_method="majority",
    description="4 modelos grandes con voto mayoritario",
    log_model=True
)


### %%

# Experimento 3: Modelos grandes con pesos (favoreciendo a los mejores)
exp3 = run_experiment(
    experiment_name="exp3_large_weighted",
    models=["llama3.1:70b", "qwen2.5:32b", "gemma2:27b", "mixtral:8x7b"],
    weights=[0.35, 0.35, 0.15, 0.15],
    temperature=0.1,
    ensemble_method="weighted",
    description="4 modelos grandes con pesos (Llama y Qwen favorecidos)",
    log_model=True
)


### %%

# Experimento 4: Solo top 2 modelos
exp4 = run_experiment(
    experiment_name="exp4_top2_avg",
    models=["llama3.1:70b", "qwen2.5:32b"],
    temperature=0.1,
    ensemble_method="average",
    description="Solo los 2 mejores modelos",
    log_model=True
)


### %%

# ==================== Experimentos con modelos pequeños ====================

# Experimento 5: Modelos pequeños con promedio
exp5 = run_experiment(
    experiment_name="exp5_small_avg",
    models=["llama3.1:8b", "qwen2.5:7b", "gemma2:9b", "mistral:7b"],
    temperature=0.1,
    ensemble_method="average",
    description="4 modelos pequeños (~7-9B) con promedio",
    log_model=False
)


### %%

# Experimento 6: Modelos medianos
exp6 = run_experiment(
    experiment_name="exp6_medium_avg",
    models=["qwen2.5:14b", "gemma2:27b", "llama3.1:8b"],
    temperature=0.1,
    ensemble_method="average",
    description="Modelos medianos (8-27B) con promedio",
    log_model=False
)


### %%

# Experimento 7: Mix grande + pequeño (diversidad)
exp7 = run_experiment(
    experiment_name="exp7_mixed_avg",
    models=["llama3.1:70b", "qwen2.5:14b", "llama3.1:8b", "qwen2.5:7b"],
    temperature=0.1,
    ensemble_method="average",
    description="Mezcla de modelos grandes y pequeños (diversidad)",
    log_model=False
)


### %%

# ==================== Otras variaciones ====================

# Experimento 8: Solo un modelo (baseline)
exp8 = run_experiment(
    experiment_name="exp8_baseline_llama70b",
    models=["llama3.1:70b"],
    temperature=0.1,
    ensemble_method="single",
    description="Solo llama3.1:70b como baseline",
    log_model=False
)


### %%

# Experimento 9: Promedio con temperature alta
exp9 = run_experiment(
    experiment_name="exp9_avg_temp0.7",
    models=["llama3.1:70b", "qwen2.5:32b", "gemma2:27b", "mixtral:8x7b"],
    temperature=0.7,
    ensemble_method="average",
    description="Promedio con temperature=0.7 para mayor diversidad de outputs",
    log_model=False
)


### %%

print("\n" + "="*80)
print("TODOS LOS EXPERIMENTOS TERMINADOS")
print("="*80)