import time
import torch
import gradio as gr
from diffusers import AutoPipelineForText2Image, StableDiffusionPipeline

# 1. Nombres de los modelos (Medio para GPU / Ultraligero para poca VRAM o CPU)
MOD_MEDIO = "stabilityai/sdxl-turbo"
MOD_LIGERO = "segmind/tiny-sd"

# 2. Detección automática de hardware (GPU CUDA o CPU de respaldo)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
tipo_dato = torch.float16 if dispositivo == "cuda" else torch.float32

# Cargamos el modelo medio (SDXL-Turbo)
pipe_medio = AutoPipelineForText2Image.from_pretrained(
    MOD_MEDIO,
    torch_dtype=tipo_dato,
    variant="fp16" if dispositivo == "cuda" else None
).to(dispositivo)

# Cargamos el modelo ultraligero (Tiny-SD)
pipe_ligero = StableDiffusionPipeline.from_pretrained(
    MOD_LIGERO,
    torch_dtype=tipo_dato
).to(dispositivo)


# 3. Funciones modulares (listas para importar luego en app.py)
def generar_medio(prompt_en, pasos=2):
    if not prompt_en or not prompt_en.strip():
        return None, "0.00 s"

    inicio = time.time()
    # SDXL-Turbo funciona con guidance_scale=0.0 y entre 1 y 4 pasos
    imagen = pipe_medio(
        prompt=prompt_en,
        num_inference_steps=int(pasos),
        guidance_scale=0.0
    ).images[0]

    tiempo = f"{time.time() - inicio:.3f} s ({dispositivo.upper()})"
    return imagen, tiempo


def generar_ligero(prompt_en, pasos=15):
    if not prompt_en or not prompt_en.strip():
        return None, "0.00 s"

    inicio = time.time()
    # Tiny-SD es Stable Diffusion clásico (guidance_scale=7.5)
    imagen = pipe_ligero(
        prompt=prompt_en,
        num_inference_steps=int(pasos),
        guidance_scale=7.5
    ).images[0]

    tiempo = f"{time.time() - inicio:.3f} s ({dispositivo.upper()})"
    return imagen, tiempo


# 4. Interfaz con pestañas para probar ambos por separado
if __name__ == "__main__":
    with gr.Blocks(title="Fase 2: Generador 2D (Medio vs Ligero)") as demo:
        gr.Markdown(f"# Fase 2: Generación de Diseño 2D | Ejecutando en: **{dispositivo.upper()}**")

        # Pestaña 1: Modelo Medio (Calidad y velocidad en GPU)
        with gr.Tab("Modelo Medio: SDXL-Turbo (~3.5 GB)"):
            gr.Interface(
                fn=generar_medio,
                inputs=[
                    gr.Textbox(label="Prompt en Inglés (salida de Fase 1)", lines=2),
                    gr.Slider(minimum=1, maximum=4, value=2, step=1, label="Pasos de inferencia")
                ],
                outputs=[
                    gr.Image(label="Diseño 2D Generado (Salida hacia Fase 3)", type="pil"),
                    gr.Textbox(label="Tiempo de ejecución")
                ],
                examples=[
                    ["A futuristic monument in Monzalbarba town square, 3D concept art", 2],
                    ["A medieval brick tower under a starry sky, isometric architectural render", 3]
                ]
            )

        # Pestaña 2: Modelo Ligero (Apto para CPU o poca VRAM)
        with gr.Tab("Modelo Ligero: Segmind Tiny-SD (~1.5 GB)"):
            gr.Interface(
                fn=generar_ligero,
                inputs=[
                    gr.Textbox(label="Prompt en Inglés (salida de Fase 1)", lines=2),
                    gr.Slider(minimum=10, maximum=25, value=15, step=5, label="Pasos de inferencia")
                ],
                outputs=[
                    gr.Image(label="Diseño 2D Generado (Salida hacia Fase 3)", type="pil"),
                    gr.Textbox(label="Tiempo de ejecución")
                ],
                examples=[
                    ["A futuristic monument in Monzalbarba town square, 3D concept art", 15],
                    ["A medieval brick tower under a starry sky, architectural sketch", 15]
                ]
            )

    demo.launch()