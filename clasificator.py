import time
import torch
import gradio as gr
from transformers import pipeline

# 1. Nombres de los modelos de clasificación Zero-Shot
MOD_MEDIO = "facebook/bart-large-mnli"
MOD_LIGERO = "valhalla/distilbart-mnli-12-3"

# 2. Detección automática de hardware (0 = GPU CUDA, -1 = CPU)
dispositivo_id = 0 if torch.cuda.is_available() else -1
nombre_hw = "GPU (CUDA)" if dispositivo_id == 0 else "CPU"

# Cargamos ambos pipelines de transformers
pipe_medio = pipeline(
    task="zero-shot-classification",
    model=MOD_MEDIO,
    device=dispositivo_id
)

pipe_ligero = pipeline(
    task="zero-shot-classification",
    model=MOD_LIGERO,
    device=dispositivo_id
)


# 3. Función auxiliar común (recibe el texto en inglés y las etiquetas separadas por comas)
def ejecutar_clasificacion(texto_en, etiquetas_str, pipe):
    if not texto_en or not texto_en.strip():
        return {}, "0.00 s"

    # Limpiamos las categorías escritas por el usuario en una lista
    etiquetas = [e.strip() for e in etiquetas_str.split(",") if e.strip()]
    if not etiquetas:
        return {}, "0.00 s"

    inicio = time.time()

    # Ejecutamos la clasificación Zero-Shot
    resultado = pipe(texto_en, candidate_labels=etiquetas)

    # Convertimos las listas 'labels' y 'scores' en un diccionario {etiqueta: probabilidad} para gr.Label
    puntuaciones = dict(zip(resultado["labels"], resultado["scores"]))

    tiempo = f"{time.time() - inicio:.3f} s ({nombre_hw})"
    return puntuaciones, tiempo


# Funciones modulares listas para importar en app.py
def clasificar_medio(texto_en, etiquetas_str):
    return ejecutar_clasificacion(texto_en, etiquetas_str, pipe_medio)


def clasificar_ligero(texto_en, etiquetas_str):
    return ejecutar_clasificacion(texto_en, etiquetas_str, pipe_ligero)


# 4. Interfaz de prueba aislada con pestañas
if __name__ == "__main__":
    etiquetas_defecto = "Architecture, Furniture, Vehicle, Sculpture, Product Design, Digital Art"

    with gr.Blocks(title="Fase 4: Clasificador Zero-Shot") as demo:
        gr.Markdown(f"# Fase 4: Clasificación Automática del Diseño (Zero-Shot) | Hardware: **{nombre_hw}**")

        # Pestaña 1: Modelo Medio (BART-Large)
        with gr.Tab("Modelo Medio: BART-Large MNLI (~1.6 GB)"):
            gr.Interface(
                fn=clasificar_medio,
                inputs=[
                    gr.Textbox(label="Descripción en Inglés (salida de Fase 1)", lines=2),
                    gr.Textbox(label="Categorías candidatas (separadas por comas)", value=etiquetas_defecto)
                ],
                outputs=[
                    gr.Label(label="Probabilidad por Categoría", num_top_classes=4),
                    gr.Textbox(label="Tiempo de ejecución")
                ],
                examples=[
                    ["A futuristic monument in Monzalbarba town square, 3D concept art", etiquetas_defecto],
                    ["An ergonomic wooden chair with minimalist curves", etiquetas_defecto]
                ]
            )

        # Pestaña 2: Modelo Ligero (DistilBART)
        with gr.Tab("Modelo Ligero: DistilBART MNLI (~900 MB)"):
            gr.Interface(
                fn=clasificar_ligero,
                inputs=[
                    gr.Textbox(label="Descripción en Inglés (salida de Fase 1)", lines=2),
                    gr.Textbox(label="Categorías candidatas (separadas por comas)", value=etiquetas_defecto)
                ],
                outputs=[
                    gr.Label(label="Probabilidad por Categoría", num_top_classes=4),
                    gr.Textbox(label="Tiempo de ejecución")
                ],
                examples=[
                    ["A futuristic monument in Monzalbarba town square, 3D concept art", etiquetas_defecto],
                    ["A sports electric car prototype with aerodynamic lines", etiquetas_defecto]
                ]
            )

    demo.launch()