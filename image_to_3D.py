import time
import torch
import gradio as gr
from transformers import pipeline

# 1. Nombres de los modelos de estimación de profundidad 3D
MOD_MEDIO = "depth-anything/Depth-Anything-V2-Base-hf"
MOD_LIGERO = "depth-anything/Depth-Anything-V2-Small-hf"

# 2. Detección automática de hardware (0 = primera GPU CUDA, -1 = CPU)
dispositivo_id = 0 if torch.cuda.is_available() else -1
nombre_hw = "GPU (CUDA)" if dispositivo_id == 0 else "CPU"

# Cargamos ambos pipelines de transformers
pipe_medio = pipeline(
    task="depth-estimation",
    model=MOD_MEDIO,
    device=dispositivo_id
)

pipe_ligero = pipeline(
    task="depth-estimation",
    model=MOD_LIGERO,
    device=dispositivo_id
)


# 3. Función auxiliar común (recibe una imagen PIL de la Fase 2 y devuelve el mapa 3D)
def ejecutar_esquema_3d(imagen_pil, pipe):
    if imagen_pil is None:
        return None, "0.00 s"

    inicio = time.time()

    # El pipeline devuelve un diccionario; la clave "depth" contiene la imagen PIL en escala de grises
    resultado = pipe(imagen_pil)
    mapa_profundidad = resultado["depth"]

    tiempo = f"{time.time() - inicio:.3f} s ({nombre_hw})"
    return mapa_profundidad, tiempo


# Funciones modulares listas para importar en app.py
def esquematizar_medio(imagen_pil):
    return ejecutar_esquema_3d(imagen_pil, pipe_medio)


def esquematizar_ligero(imagen_pil):
    return ejecutar_esquema_3d(imagen_pil, pipe_ligero)


# 4. Interfaz de prueba aislada con pestañas
if __name__ == "__main__":
    with gr.Blocks(title="Fase 3: Esquematizado 3D / Profundidad") as demo:
        gr.Markdown(f"# Fase 3: Esquematizado de Relieve 3D (Image → Depth) | Hardware: **{nombre_hw}**")

        # Pestaña 1: Modelo Medio (Mayor precisión en volúmenes)
        with gr.Tab("Modelo Medio: Depth-Anything V2 Base (~390 MB)"):
            gr.Interface(
                fn=esquematizar_medio,
                inputs=gr.Image(label="Diseño 2D de entrada (salida de Fase 2)", type="pil"),
                outputs=[
                    gr.Image(label="Mapa de Profundidad / Relieve 3D", type="pil"),
                    gr.Textbox(label="Tiempo de ejecución")
                ]
            )

        # Pestaña 2: Modelo Ligero (Ultraligero para CPU o poca VRAM)
        with gr.Tab("Modelo Ligero: Depth-Anything V2 Small (~100 MB)"):
            gr.Interface(
                fn=esquematizar_ligero,
                inputs=gr.Image(label="Diseño 2D de entrada (salida de Fase 2)", type="pil"),
                outputs=[
                    gr.Image(label="Mapa de Profundidad / Relieve 3D", type="pil"),
                    gr.Textbox(label="Tiempo de ejecución")
                ]
            )

    demo.launch()