import time
import torch
import gradio as gr
from transformers import pipeline

# 1. Nombres de los modelos
MOD_TENCENT = "tencent/Hy-MT3-1.8B"
MOD_QWEN = "Qwen/Qwen2.5-1.5B-Instruct"

# 2. Cargamos ambos pipelines en GPU
pipe_tencent = pipeline("text-generation", model=MOD_TENCENT, torch_dtype=torch.bfloat16, device_map="auto")
pipe_qwen = pipeline("text-generation", model=MOD_QWEN, torch_dtype=torch.bfloat16, device_map="auto")

# 3. Función auxiliar común para ejecutar cualquier modelo y medir su tiempo
def ejecutar_traduccion(texto, pipe):
    if not texto or not texto.strip():
        return "", "0.00 s"

    inicio = time.time()

    mensaje = [
        {"role": "user", "content": f"Translate the following Spanish text into English, without any explanation:\n\n{texto}"}
    ]
    resultado = pipe(mensaje, max_new_tokens=128)
    traduccion = resultado[0]["generated_text"][-1]["content"]

    tiempo = f"{time.time() - inicio:.3f} s"
    return traduccion, tiempo

# Funciones específicas para conectar cada pestaña (y que importará app.py)
def traducir_tencent(texto):
    return ejecutar_traduccion(texto, pipe_tencent)

def traducir_qwen(texto):
    return ejecutar_traduccion(texto, pipe_qwen)

# 4. Interfaz con pestañas (solo se lanza si ejecutas este archivo directamente)
if __name__ == "__main__":
    with gr.Blocks(title="Comparador de Traductores IA") as demo:
        gr.Markdown("# Comparador de Modelos de Traducción (ES → EN)")

        # Pestaña 1: Modelo de Tencent
        with gr.Tab("Modelo 1: Tencent Hy-MT3 (1.8B)"):
            gr.Interface(
                fn=traducir_tencent,
                inputs=gr.Textbox(label="Texto en Español", placeholder="Escribe aquí...", lines=3),
                outputs=[
                    gr.Textbox(label="Traducción al Inglés"),
                    gr.Textbox(label="Tiempo de ejecución")
                ],
                examples=[
                    ["Un cartel futurista de las fiestas del ayuntamiento de Monzalbarba"],
                    ["Una torre medieval de ladrillo bajo un cielo estrellado"]
                ]
            )

        # Pestaña 2: Modelo de Qwen
        with gr.Tab("Modelo 2: Qwen 2.5 (1.5B)"):
            gr.Interface(
                fn=traducir_qwen,
                inputs=gr.Textbox(label="Texto en Español", placeholder="Escribe aquí...", lines=3),
                outputs=[
                    gr.Textbox(label="Traducción al Inglés"),
                    gr.Textbox(label="Tiempo de ejecución")
                ],
                examples=[
                    ["Un cartel futurista de las fiestas del ayuntamiento de Monzalbarba"],
                    ["Una torre medieval de ladrillo bajo un cielo estrellado"]
                ]
            )

    demo.launch()