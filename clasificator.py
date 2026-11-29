import time
import torch
import gradio as gr
from transformers import pipeline

# 1. Modelos Image-to-Text (BLIP)
MOD_MEDIO = "Salesforce/blip-image-captioning-large"
MOD_LIGERO = "Salesforce/blip-image-captioning-base"

# 2. Detección automática de hardware
dispositivo_id = 0 if torch.cuda.is_available() else -1
nombre_hw = "GPU (CUDA)" if dispositivo_id == 0 else "CPU"

pipe_medio = pipeline("image-to-text", model=MOD_MEDIO, device=dispositivo_id)
pipe_ligero = pipeline("image-to-text", model=MOD_LIGERO, device=dispositivo_id)


# 3. Función común: extrae contexto/categoría de cualquier imagen PIL
def ejecutar_etiquetado(imagen_pil, pipe):
    if imagen_pil is None:
        return "", "0.00 s (Omitido)"

    inicio = time.time()

    # Pasamos tanto la imagen como el texto guía requerido por la nueva API de transformers
    resultado = pipe(images=imagen_pil, text="a scene of")
    contexto = resultado[0]["generated_text"].strip().capitalize()

    tiempo = f"{time.time() - inicio:.3f} s ({nombre_hw})"
    return contexto, tiempo


def clasificar_medio(imagen_pil):
    return ejecutar_etiquetado(imagen_pil, pipe_medio)


def clasificar_ligero(imagen_pil):
    return ejecutar_etiquetado(imagen_pil, pipe_ligero)


# 4. Interfaz aislada
if __name__ == "__main__":
    with gr.Blocks(title="Extractor de Contexto Visual (Image-to-Text)") as demo:
        gr.Markdown(f"# Extractor de Contexto / Categoría Visual | Hardware: **{nombre_hw}**")
        with gr.Tab("Modelo Medio: BLIP Large"):
            gr.Interface(
                fn=clasificar_medio,
                inputs=gr.Image(label="Imagen de referencia o boceto", type="pil"),
                outputs=[gr.Textbox(label="Contexto / Categoría detectada"), gr.Textbox(label="Tiempo")]
            )
        with gr.Tab("Modelo Ligero: BLIP Base"):
            gr.Interface(
                fn=clasificar_ligero,
                inputs=gr.Image(label="Imagen de referencia o boceto", type="pil"),
                outputs=[gr.Textbox(label="Contexto / Categoría detectada"), gr.Textbox(label="Tiempo")]
            )
    demo.launch()