# paso2_zero_shot_ensemble_CHECKPOINT.py - CON GUARDADO INCREMENTAL
import json
import os
import numpy as np
import requests
import time
from tqdm import tqdm
import psutil
import GPUtil
from datetime import datetime

# ====================== CONFIGURACIÓN ======================
USE_OLLAMA = True
MODELOS = ["llama3.2:3b", "qwen2.5:3b", "gemma2:2b"]
MAX_WORKERS = 1
DATA_PATH = "data/raw/dev.json"
OUTPUT_PRED = "data/predictions/zero_shot_ensemble_dev.jsonl"
CHECKPOINT_DIR = "data/predictions/checkpoints"
os.makedirs("data/predictions", exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ====================== MONITOREO ======================
def get_gpu_info():
    """Obtiene info de uso de GPU"""
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            return {
                "usage": gpu.load * 100,
                "memory_used": gpu.memoryUsed,
                "memory_total": gpu.memoryTotal,
                "temperature": gpu.temperature
            }
    except:
        pass
    return None

def get_ram_info():
    """Obtiene info de RAM"""
    mem = psutil.virtual_memory()
    return {
        "used_gb": mem.used / (1024**3),
        "total_gb": mem.total / (1024**3),
        "percent": mem.percent
    }

def print_system_status():
    """Muestra estado del sistema"""
    ram = get_ram_info()
    gpu = get_gpu_info()
    
    status = f"RAM: {ram['used_gb']:.1f}/{ram['total_gb']:.1f}GB ({ram['percent']:.0f}%)"
    
    if gpu:
        status += f" | GPU: {gpu['memory_used']}/{gpu['memory_total']}MB ({gpu['usage']:.0f}%) {gpu['temperature']}°C"
    
    return status

# ====================== CHECKPOINT MANAGEMENT ======================
def get_checkpoint_files():
    """Obtiene archivos de checkpoint existentes"""
    checkpoints = {}
    for model in MODELOS:
        checkpoint_file = f"{CHECKPOINT_DIR}/checkpoint_{model.replace(':', '_')}.json"
        if os.path.exists(checkpoint_file):
            checkpoints[model] = checkpoint_file
    return checkpoints

def load_checkpoint(model_name):
    """Carga checkpoint de un modelo específico"""
    checkpoint_file = f"{CHECKPOINT_DIR}/checkpoint_{model_name.replace(':', '_')}.json"
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r') as f:
                data = json.load(f)
                print(f"   Checkpoint cargado: {len(data['predictions'])} ejemplos")
                return data['predictions']
        except Exception as e:
            print(f"   Error cargando checkpoint: {e}")
    return {}

def save_checkpoint(model_name, predictions, completed=False):
    """Guarda checkpoint de un modelo"""
    checkpoint_file = f"{CHECKPOINT_DIR}/checkpoint_{model_name.replace(':', '_')}.json"
    checkpoint_data = {
        "model": model_name,
        "timestamp": datetime.now().isoformat(),
        "completed": completed,
        "predictions": predictions
    }
    
    try:
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        return True
    except Exception as e:
        print(f"   Error guardando checkpoint: {e}")
        return False

def save_progress(model_name, example_id, prediction):
    """Guarda progreso después de cada ejemplo (más frecuente)"""
    progress_file = f"{CHECKPOINT_DIR}/progress_{model_name.replace(':', '_')}.jsonl"
    try:
        with open(progress_file, 'a') as f:
            f.write(json.dumps({"id": example_id, "prediction": prediction, "timestamp": datetime.now().isoformat()}) + '\n')
        return True
    except:
        return False

def load_progress(model_name):
    """Carga progreso desde archivo JSONL"""
    progress_file = f"{CHECKPOINT_DIR}/progress_{model_name.replace(':', '_')}.jsonl"
    predictions = {}
    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    predictions[data['id']] = data['prediction']
            print(f"   Progreso cargado: {len(predictions)} ejemplos")
        except Exception as e:
            print(f"   Error cargando progreso: {e}")
    return predictions

def cleanup_checkpoints():
    """Limpia archivos de checkpoint al finalizar exitosamente"""
    print("\nLimpieza de archivos de checkpoint (al completar proceso)")
    for model in MODELOS:
        checkpoint_file = f"{CHECKPOINT_DIR}/checkpoint_{model.replace(':', '_')}.json"
        progress_file = f"{CHECKPOINT_DIR}/progress_{model.replace(':', '_')}.jsonl"
        
        for file_path in [checkpoint_file, progress_file]:
            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    print(f"   Eliminado: {os.path.basename(file_path)}")
                except Exception as e:
                    print(f"   No se pudo eliminar {file_path}: {e}")

# ====================== PROMPT ======================
PROMPT_TEMPLATE = """You are an expert in word sense disambiguation.

Story:
{precontext}

Ambiguous sentence: {sentence}
{ending_part}

Meaning to evaluate: "{meaning}"
Example of this meaning: "{example}"

Rate from 1 to 5 how plausible this meaning is in the full story (1 = impossible, 5 = perfect fit).
Answer ONLY with a number 1, 2, 3, 4 or 5. No explanation.

Rating:"""

def call_model(model, prompt):
    """Llama al modelo via Ollama API con timeout y reintentos"""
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
                        "temperature": 0.1,
                        "num_predict": 10,
                        "num_ctx": 2048,
                        "num_gpu": 1,
                        "num_thread": 4
                    }
                },
                timeout=90
            )
            r.raise_for_status()
            resp = r.json()["response"].strip()
            
            # Extraer el primer número 1-5
            for c in resp:
                if c in "12345":
                    return int(c)
            
            # Si no encuentra número, buscar en primeras palabras
            words = resp.split()[:3]
            for word in words:
                if word.strip(".,!?") in ["1","2","3","4","5"]:
                    return int(word.strip(".,!?"))
            
            return 3  # Valor por defecto
            
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            return 3
            
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            return 3
    
    return 3

def prepare_prompt(sample):
    """Prepara el prompt para un ejemplo"""
    ending_part = ""
    if sample.get("ending", "").strip():
        ending_part = f"Ending: {sample['ending'].strip()}"
    
    return PROMPT_TEMPLATE.format(
        precontext=sample["precontext"],
        sentence=sample["sentence"],
        ending_part=ending_part,
        meaning=sample["judged_meaning"],
        example=sample["example_sentence"]
    )

# ====================== MAIN CON CHECKPOINT ======================
def main():
    print("=" * 80)
    print("Ensemble Zero-Shot con checkpoint (con recuperación segura)")
    print("=" * 80)
    
    # Verificar Ollama
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        r.raise_for_status()
        print("Ollama está corriendo correctamente")
    except:
        print("ERROR: Ollama no está corriendo")
        print("Por favor, ejecuta: ollama serve")
        return
    
    # Verificar modelos instalados
    available_models = r.json().get("models", [])
    available_names = [m["name"] for m in available_models]
    
    print(f"\nModelos disponibles detectados: {len(available_names)}")
    for m in available_names:
        print(f"  - {m}")
    
    missing = [m for m in MODELOS if m not in available_names]
    if missing:
        print("\nFaltan algunos modelos. Por favor descarga usando:")
        for m in missing:
            print(f"  ollama pull {m}")
        return
    
    # Cargar datos de desarrollo
    if not os.path.exists(DATA_PATH):
        print(f"\nERROR: No se encuentra el archivo de datos {DATA_PATH}")
        return
    
    data = json.load(open(DATA_PATH))
    
    print(f"\nProcesando {len(data)} ejemplos con {len(MODELOS)} modelos")
    print(f"Modelos configurados: {', '.join(MODELOS)}")
    print(f"Directorio de checkpoints: {CHECKPOINT_DIR}")
    print(f"\n{print_system_status()}")
    
    # Verificar checkpoints existentes
    existing_checkpoints = get_checkpoint_files()
    if existing_checkpoints:
        print("\nSe han detectado checkpoints previos:")
        for model, file in existing_checkpoints.items():
            print(f"   - {model}")
        print("   Continuando desde el último estado obtenido.")
    print("=" * 80)
    
    start_time = time.time()
    
    # Almacenar todas las predicciones por modelo
    all_predictions = {}
    
    # Procesar CADA MODELO por separado
    for model_idx, model_name in enumerate(MODELOS):
        print(f"\nProcesando: {model_name} ({model_idx + 1}/{len(MODELOS)})")
        
        # Cargar progreso existente para este modelo
        checkpoint_predictions = load_checkpoint(model_name)
        progress_predictions = load_progress(model_name)
        
        # Combinar checkpoints (preferir progress más reciente)
        existing_predictions = {**checkpoint_predictions, **progress_predictions}
        
        # Calcular ejemplos pendientes
        remaining_examples = {idx: sample for idx, sample in data.items() 
                             if idx not in existing_predictions}
        
        print(f"   Progresados previamente: {len(existing_predictions)}/{len(data)}")
        print(f"   Ejemplos pendientes: {len(remaining_examples)}")
        
        if not remaining_examples:
            print(f"   {model_name} ya está completo, saltando esta iteración.")
            all_predictions[model_name] = existing_predictions
            continue
        
        # Barra de progreso para este modelo
        with tqdm(total=len(remaining_examples), desc=f"{model_name[:8]}", unit="ej", ncols=120) as pbar:
            current_predictions = existing_predictions.copy()
            
            for idx, sample in remaining_examples.items():
                prompt = prepare_prompt(sample)
                prediction = call_model(model_name, prompt)
                
                # Actualizar predicciones
                current_predictions[idx] = prediction
                
                # Guardar progreso al finalizar cada ejemplo
                save_progress(model_name, idx, prediction)
                
                # Actualizar barra
                pbar.set_postfix_str(f"ID:{idx} -> {prediction} | {print_system_status()}")
                pbar.update(1)
                
                # Pequeña pausa entre ejemplos
                time.sleep(0.3)
            
            # Guardar checkpoint completo al finalizar el modelo
            save_checkpoint(model_name, current_predictions, completed=True)
            all_predictions[model_name] = current_predictions
        
        print(f"{model_name} completado")
        print(print_system_status())
    
    # Combinar predicciones (ensemble por promedio redondeado)
    print(f"\nCombinando predicciones de {len(MODELOS)} modelos...")
    final_predictions = []
    
    for idx in data.keys():
        votes = [all_predictions[model][idx] for model in MODELOS]
        final_vote = round(np.mean(votes))
        final_vote = max(1, min(5, final_vote))
        
        final_predictions.append({
            "id": idx, 
            "prediction": final_vote,
            "individual_votes": votes,
            "ensemble_method": "average_round"
        })
    
    # Guardar predicciones finales
    with open(OUTPUT_PRED, "w") as f:
        for p in final_predictions:
            f.write(json.dumps(p) + "\n")
    
    elapsed = time.time() - start_time
    
    print("=" * 80)
    print(f"\nProceso completado exitosamente.")
    print(f"Archivo de predicciones finales: {OUTPUT_PRED}")
    print(f"Tiempo total utilizado: {elapsed/60:.1f} minutos")
    print(f"Velocidad: {len(data)/(elapsed/60):.1f} ejemplos por minuto")
    
    # Limpiar checkpoints ya que terminamos exitosamente
    cleanup_checkpoints()
    
    print(f"\n{print_system_status()}")
    
    # Mostrar resumen de combinación (primeros 3 ejemplos)
    print("\nResumen de combinación sobre los primeros 3 ejemplos:")
    sample_ids = list(data.keys())[:3]
    for sample_id in sample_ids:
        votes = [all_predictions[model][sample_id] for model in MODELOS]
        final = next(p["prediction"] for p in final_predictions if p["id"] == sample_id)
        print(f"ID {sample_id}: {votes} -> {final}")

if __name__ == "__main__":
    main()