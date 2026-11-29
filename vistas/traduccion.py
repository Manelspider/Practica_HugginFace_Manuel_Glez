"""Vista de comparación de traductores."""

import gradio as gr

from controladores.comparacion import comparar
from vistas.comparacion import ajustar_resultados


def crear_vista(traducir_opus, traducir_nllb):
    """Construye una vista con entrada común para los dos traductores."""

    def ejecutar(texto, seleccion):
        yield from comparar(seleccion, traducir_opus, traducir_nllb, (texto,), (texto,))

    with gr.Blocks(title="Comparador de traductores IA") as demo:
        gr.Markdown("# Comparador de traducción · español a inglés")
        gr.Markdown("Los modelos se ejecutan en orden. Los tiempos no incluyen su carga inicial.")
        texto = gr.Textbox(label="Texto en español", placeholder="Escribe aquí...", lines=3)
        seleccion = gr.Radio(
            choices=[("OPUS-MT · ligero", "ligero"), ("NLLB · alternativo", "alternativo"),
                     ("Comparar ambos", "ambos")],
            value="ligero", label="Modelo",
        )
        boton = gr.Button("Traducir", variant="primary")
        gr.Examples(
            examples=[
                ["Un cartel futurista de las fiestas del ayuntamiento de Monzalbarba"],
                ["Una torre medieval de ladrillo bajo un cielo estrellado"],
            ],
            inputs=texto,
        )
        with gr.Row():
            with gr.Column() as panel_ligero:
                resultado_ligero = gr.Textbox(label="Traducción · OPUS-MT", interactive=False)
                tiempo_ligero = gr.Textbox(label="Tiempo · OPUS-MT", interactive=False)
            with gr.Column(visible=False) as panel_alternativo:
                resultado_alternativo = gr.Textbox(label="Traducción · NLLB", interactive=False)
                tiempo_alternativo = gr.Textbox(label="Tiempo · NLLB", interactive=False)
        resultados = [resultado_ligero, tiempo_ligero, resultado_alternativo, tiempo_alternativo]
        seleccion.change(ajustar_resultados, seleccion, [panel_ligero, panel_alternativo, *resultados])
        boton.click(ejecutar, [texto, seleccion], resultados)

    return demo
