import json

# Archivo de entrada y salida
input_path = "input/ref/solutions_final.jsonl"
output_path = "input/ref/solution.jsonl"

# Leer el archivo JSONL "grande" (un solo dict gigante en varias líneas)
with open(input_path, "r", encoding="utf-8") as fin:
    data = json.load(fin)  # Diccionario de diccionarios

# Prepara una lista con la estructura solicitada
lines = []
for id_, entry in data.items():
    labels = entry.get("choices", [])
    # El output debe ser: {"id": <id>, "label": [<int>, ...]}
    obj = {
        "id": str(id_),
        "label": labels
    }
    lines.append(obj)

# Guardar en formato JSONL, cada línea un dict simple
with open(output_path, "w", encoding="utf-8") as fout:
    for obj in lines:
        fout.write(json.dumps(obj) + "\n")