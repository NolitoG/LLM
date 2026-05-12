# Week 6 — NLP: Encoder-Decoder + Atención + Pretrained Embeddings

Material y entregable del curso de NLP, Semana 6.

## Contenido

| Archivo | Descripción |
|---|---|
| `Code/5-Encoder_Decoder_+_Atención_+_Pre_trained_Embeddings.ipynb` | Ejemplo dado: traducción automática EN → ES (Encoder-Decoder + Atención de Luong + embeddings pre-entrenados de spaCy). |
| `Code/6-Resumenes_CNN_DailyMail_Encoder_Decoder_Atencion.ipynb` | **Entregable del taller.** Generación de resúmenes en inglés sobre el dataset `cnn_dailymail` reutilizando la misma arquitectura. |
| `Lecture09-NLP.pdf`, `Semana-09.pdf` | Material de clase. |

## Taller — entregable

> *"Consulte acerca de la base de datos `cnn_dailymail` de Hugging Face. ¿Qué problema le permitiría resolver un modelo que se entrene con esta base de datos? Cargue la base de datos en el notebook desde Hugging Face. Entrene su propio arquitectura Encoder-Decoder + Atención + pretrained embeddings para resolver esta tarea y muestre que tal funciona."*

Lo entregado está en `Code/6-Resumenes_CNN_DailyMail_Encoder_Decoder_Atencion.ipynb`:

1. **Sección teórica** sobre `cnn_dailymail` y el problema que resuelve (resumen automático abstractivo).
2. **Carga del dataset** desde Hugging Face con la librería `datasets`.
3. **Preprocesamiento**: limpieza ligera, truncamiento de artículos a 120 palabras y resúmenes a 35, tokens `<start>`/`<end>`, vocabulario acotado.
4. **Embeddings pre-entrenados** con spaCy (`en_core_web_md`, 300-d).
5. **Arquitectura Encoder–Decoder LSTM + Atención (Luong)** definida en Keras.
6. **Entrenamiento** con `EarlyStopping` sobre 20K muestras.
7. **Inferencia** con greedy decoding **y** beam search + bloqueo de bigramas (mejora la calidad sin reentrenar).
8. **(Opcional) V2** con vocabulario reducido (15K) y embeddings entrenables para mejor fidelidad.

## Cómo correrlo

### Requisitos

- Python 3.10+
- TensorFlow 2.x
- `datasets` (Hugging Face)
- spaCy + modelo `en_core_web_md`
- `matplotlib`

### Instalación

```bash
python -m venv .venv
source .venv/bin/activate
pip install datasets tensorflow spacy matplotlib jupyter
python -m spacy download en_core_web_md
```

### Ejecución

```bash
jupyter notebook Code/6-Resumenes_CNN_DailyMail_Encoder_Decoder_Atencion.ipynb
```

Ejecutar las celdas en orden. El entrenamiento toma ~40 min en CPU con `NUM_TRAIN = 20000`. Para una prueba rápida, bajar `NUM_TRAIN = 5000` y `EPOCHS = 5` en las celdas correspondientes.

## Notas

- Los **modelos entrenados** (`.h5` / `.keras`) no se versionan en el repo (exceden el límite de 100 MB por archivo de GitHub). Para reproducir, basta con re-ejecutar el notebook.
- El **cache de Hugging Face** (`~/.cache/huggingface/`) se descarga la primera vez (~600 MB) y se reutiliza en ejecuciones siguientes.
