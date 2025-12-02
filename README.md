# SemEval 2026 - Word Sense Disambiguation (WSD)

Proyecto para la competencia SemEval 2026 sobre Word Sense Disambiguation (Desambiguación de Sentidos de Palabras) utilizando métodos de ensemble zero-shot con modelos de lenguaje grandes (LLMs).

## 📋 Descripción

Este proyecto implementa un sistema de desambiguación de sentidos de palabras utilizando múltiples modelos de lenguaje grandes a través de Ollama, combinando sus predicciones mediante diferentes estrategias de ensemble. El proyecto utiliza MLflow para el seguimiento de experimentos y la gestión de modelos.

## 🚀 Características

- **Ensemble Zero-Shot**: Combina predicciones de múltiples modelos LLM sin entrenamiento previo
- **Múltiples Modelos**: Soporte para varios modelos (Llama, Qwen, Gemma, Mistral, Mixtral)
- **Estrategias de Ensemble**: Diferentes métodos para combinar predicciones (votación mayoritaria, promedio ponderado, etc.)
- **MLflow Integration**: Seguimiento completo de experimentos y versionado de modelos
- **Checkpointing**: Guardado incremental de predicciones para recuperación ante fallos
- **Monitoreo de Recursos**: Seguimiento de uso de GPU, RAM y CPU durante la ejecución

## 📁 Estructura del Proyecto

```
semeval_2026/
├── data/                    # Datos del proyecto
│   ├── raw/                # Datos originales (dev.json, solution.jsonl)
│   ├── predictions/        # Predicciones generadas
│   └── output/             # Archivos listos para submission
├── scripts/                # Scripts principales
│   ├── semeval_2026_mlflow.py    # Script principal con MLflow
│   ├── zero_shot_ensemble.py     # Ensemble zero-shot
│   ├── prepare_submission.py     # Preparar archivos para submission
│   ├── scoring.py                # Evaluación de resultados
│   ├── format_check.py           # Verificación de formato
│   └── test_leakage.py           # Tests de data leakage
├── notebooks/              # Notebooks de Jupyter
├── configs/                # Archivos de configuración
├── models/                 # Modelos guardados
├── mlruns/                 # MLflow tracking (experimentos)
├── src/                    # Código fuente del paquete
├── tests/                  # Tests unitarios
├── utilities/              # Utilidades auxiliares
├── requirements.txt        # Dependencias Python
├── setup.py               # Configuración del paquete
└── activate_env.sh        # Script para activar entorno virtual
```

## 🛠️ Instalación

### Requisitos Previos

- Python 3.8 o superior
- Ollama instalado y configurado
- Git (opcional)

### Pasos de Instalación

1. **Clonar el repositorio** (si aplica):
   ```bash
   git clone <repository-url>
   cd semeval_2026
   ```

2. **Activar/Crear entorno virtual**:
   ```bash
   source activate_env.sh
   ```
   Este script detectará y activará un entorno virtual existente, o creará uno nuevo si no existe.

3. **Instalar dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Instalar y configurar Ollama**:
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama serve  # En una terminal separada o en background
   ```

5. **Descargar modelos de Ollama**:
   ```bash
   ollama pull llama3.1:70b
   ollama pull qwen2.5:32b
   ollama pull gemma2:27b
   ollama pull mixtral:8x7b
   # ... otros modelos según necesidad
   ```

## 📊 Uso

### Preparación de Datos

Coloca los archivos de datos en `data/raw/`:
- `dev.json`: Archivo de desarrollo con ejemplos
- `solution.jsonl`: Archivo de soluciones (opcional, para evaluación)

### Ejecutar Ensemble Zero-Shot

**Opción 1: Script principal con MLflow**
```bash
python scripts/semeval_2026_mlflow.py
```

**Opción 2: Script standalone**
```bash
python scripts/zero_shot_ensemble.py
```

### Configuración

Puedes modificar los modelos y parámetros en los scripts:
- `MODELOS`: Lista de modelos a usar
- `MAX_WORKERS`: Número de workers paralelos
- `DATA_PATH`: Ruta al archivo de datos
- `OUTPUT_PRED`: Ruta de salida para predicciones

### Preparar Submission

Para generar el archivo ZIP listo para submission:
```bash
python scripts/prepare_submission.py
```

Este script:
- Verifica el formato del archivo JSONL
- Limpia campos innecesarios (solo mantiene `id` y `prediction`)
- Genera un archivo ZIP con el nombre correcto (`predictions.jsonl`)

### Evaluar Resultados

```bash
python scripts/scoring.py
```

### Verificar Formato

```bash
python scripts/format_check.py
```

## 🔬 Experimentos con MLflow

El proyecto utiliza MLflow para:
- Seguimiento de experimentos
- Logging de parámetros y métricas
- Versionado de modelos
- Comparación de diferentes estrategias de ensemble

Para ver los experimentos:
```bash
mlflow ui
```

Luego abre `http://localhost:5000` en tu navegador.

## 📝 Modelos Soportados

El proyecto soporta múltiples modelos a través de Ollama:
- Llama 3.1 (70b, 8b)
- Qwen 2.5 (32b, 14b, 7b, 3b)
- Gemma 2 (27b, 9b, 2b)
- Mistral (7b)
- Mixtral (8x7b)

## 🧪 Testing

Ejecutar tests de data leakage:
```bash
python scripts/test_leakage.py
```

## 📦 Dependencias Principales

- `mlflow`: Seguimiento de experimentos
- `numpy`, `pandas`: Manipulación de datos
- `scikit-learn`: Métricas y evaluación
- `requests`: Comunicación con API de Ollama
- `tqdm`: Barras de progreso
- `psutil`, `GPUtil`: Monitoreo de recursos

Ver `requirements.txt` para la lista completa.

## 🤝 Contribución

1. Crear una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
2. Commitear tus cambios (`git commit -am 'Agregar nueva funcionalidad'`)
3. Push a la rama (`git push origin feature/nueva-funcionalidad`)
4. Crear un Pull Request


## 👥 Autores

**Principales Autores del Proyecto**

- Danp06 ([Danp06](https://github.com/Danp06))


## 🙏 Agradecimientos

- SemEval 2026 por la organización de la competencia
- Ollama por proporcionar acceso a modelos LLM locales
- MLflow por las herramientas de experimentación
