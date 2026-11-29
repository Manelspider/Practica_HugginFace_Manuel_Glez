"""Vista de comparación de modelos de profundidad."""

import gradio as gr


def crear_vista(estimar_profundidad_medio, estimar_profundidad_ligero):
    """Construye la interfaz con las funciones de profundidad recibidas."""
    with gr.Blocks(title="Fase 4: Estimación de profundidad") as demo:
        gr.Markdown("# Fase 4: Estimación de profundidad")
        gr.Markdown(
            "El resultado es un mapa de profundidad relativa, no una malla 3D. "
            "El tiempo no incluye la carga inicial del modelo."
        )
        with gr.Tab("Depth Anything V2 Base"):
            gr.Interface(
                fn=estimar_profundidad_medio,
                inputs=gr.Image(label="Imagen de entrada", type="pil"),
                outputs=[
                    gr.Image(label="Mapa de profundidad", type="pil"),
                    gr.Textbox(label="Tiempo de ejecución"),
                ],
            )
        with gr.Tab("Depth Anything V2 Small"):
            gr.Interface(
                fn=estimar_profundidad_ligero,
                inputs=gr.Image(label="Imagen de entrada", type="pil"),
                outputs=[
                    gr.Image(label="Mapa de profundidad", type="pil"),
                    gr.Textbox(label="Tiempo de ejecución"),
                ],
            )
    return demo
