"""Vista de comparación de generadores de imágenes."""

import gradio as gr


def crear_vista(generar_medio, generar_ligero):
    """Construye la interfaz con las funciones de generación recibidas."""
    with gr.Blocks(title="Fase 2: Generador 2D (Medio vs Ligero)") as demo:
        gr.Markdown("# Fase 2: Generación de Diseño 2D")
        gr.Markdown("El tiempo mostrado no incluye la carga inicial del modelo.")

        with gr.Tab("SDXL-Turbo (GPU si está disponible)"):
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
                    ["A wooden chair, centered and fully visible", 2],
                    ["A small stone statue, centered and fully visible", 3]
                ]
            )

        with gr.Tab("Tiny-SD (GPU si está disponible)"):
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
                    ["A wooden chair, centered and fully visible", 15],
                    ["A small stone statue, centered and fully visible", 15]
                ]
            )

    return demo
