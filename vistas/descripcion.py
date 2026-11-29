"""Vista de comparación de modelos de descripción."""

import gradio as gr


def crear_vista(clasificar_medio, clasificar_ligero):
    """Construye la interfaz con las funciones de descripción recibidas."""
    with gr.Blocks(title="Fase 3: Descripción de imágenes") as demo:
        gr.Markdown("# Fase 3: Descripción de imágenes")
        gr.Markdown("La descripción está en inglés. El tiempo no incluye la carga inicial del modelo.")
        with gr.Tab("BLIP Large (GPU si está disponible)"):
            gr.Interface(
                fn=clasificar_medio,
                inputs=gr.Image(label="Imagen de entrada", type="pil"),
                outputs=[gr.Textbox(label="Descripción en inglés"), gr.Textbox(label="Tiempo")]
            )
        with gr.Tab("BLIP Base (GPU si está disponible)"):
            gr.Interface(
                fn=clasificar_ligero,
                inputs=gr.Image(label="Imagen de entrada", type="pil"),
                outputs=[gr.Textbox(label="Descripción en inglés"), gr.Textbox(label="Tiempo")]
            )
    return demo
