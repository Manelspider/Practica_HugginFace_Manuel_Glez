"""Vista de comparación de traductores."""

import gradio as gr


def crear_vista(traducir_opus, traducir_nllb):
    """Construye la interfaz con las funciones de traducción recibidas."""
    with gr.Blocks(title="Comparador de Traductores IA") as demo:
        gr.Markdown("# Comparador de Modelos de Traducción (ES → EN)")
        gr.Markdown("El tiempo mostrado no incluye la carga inicial del modelo.")

        with gr.Tab("Modelo 1: OPUS-MT (GPU si está disponible)"):
            gr.Interface(
                fn=traducir_opus,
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

        with gr.Tab("Modelo 2: NLLB-200 (GPU si está disponible)"):
            gr.Interface(
                fn=traducir_nllb,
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

    return demo
