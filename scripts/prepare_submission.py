import os
import json
import zipfile
import tempfile
import shutil

def main():
    print("Este script genera un archivo .zip para submitir tu predicción en SemEval.")
    zip_basename = input("Ingresa el nombre base del archivo ZIP de salida (ej: submit_dev_1): ").strip()
    json_basename = input("Ingresa el nombre base del archivo JSONL de predicción (ej: predictions): ").strip()

    # Asegura que no incluyen la extensión por error
    if zip_basename.lower().endswith(".zip"):
        zip_basename = zip_basename[:-4]
    if json_basename.lower().endswith(".jsonl"):
        json_basename = json_basename[:-6]
    
    zip_filename = zip_basename + ".zip"
    json_filename = json_basename + ".jsonl"

    zip_path = os.path.join("data", "output", zip_filename)
    json_path = os.path.join("data", "predictions", json_filename)

    # Verifica que el archivo JSON exista
    if not os.path.isfile(json_path):
        print(f"ERROR: No se encontró el archivo {json_path}")
        return

    # Verificar formato DEL ARCHIVO JSONL y asegurarse que solo queden "id" y "prediction"
    print("Verificando y limpiando formato del archivo JSONL (solo 'id' y 'prediction')...")
    entries = []
    with open(json_path, "r", encoding="utf8") as f:
        for i, line in enumerate(f):
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError("La línea no es un objeto JSON.")
                if "id" not in obj or "prediction" not in obj:
                    raise ValueError("Falta 'id' o 'prediction' en la fila.")
                # Solo mantener los keys 'id' y 'prediction'
                clean_obj = {"id": obj["id"], "prediction": obj["prediction"]}
                entries.append(clean_obj)
            except Exception as e:
                print(f"ERROR: Línea {i+1} malformateada: {e}")
                return
    print("Formato correcto: todas las líneas tienen solo 'id' y 'prediction'.")

    # Guardar archivo limpio temporalmente con nombre predictions.jsonl
    with tempfile.TemporaryDirectory() as tempdir:
        predictions_jsonl_path = os.path.join(tempdir, "predictions.jsonl")
        with open(predictions_jsonl_path, "w", encoding="utf8") as tmpf:
            for entry in entries:
                tmpf.write(json.dumps(entry, ensure_ascii=False) + "\n")

        # Crear el zip con el archivo limpio llamado predictions.jsonl
        print(f"Creando archivo zip en: {zip_path}")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            # El archivo dentro del zip debe llamarse predictions.jsonl
            zf.write(predictions_jsonl_path, arcname="predictions.jsonl")

    print("\n¡Listo! Sube el archivo zip generado desde data/output a la plataforma.\n")

if __name__ == "__main__":
    main()