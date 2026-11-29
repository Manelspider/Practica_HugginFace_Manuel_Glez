"""Vista de comparación de generadores de imágenes."""

# Al ejecutar este archivo directamente, Python no añade la raíz del proyecto.
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from controladores.comparacion import comparar
from vistas.comparacion import ajustar_resultados


def crear_vista(generar_medio, generar_ligero):
    """Construye una vista con el mismo texto y pasos propios para cada modelo."""

    def ejecutar(texto, seleccion, pasos_ligero, pasos_alternativo):
        yield from comparar(
            seleccion, generar_ligero, generar_medio,
            (texto, pasos_ligero), (texto, pasos_alternativo),
        )

    def ajustar(seleccion):
        return (
            *ajustar_resultados(seleccion),
            gr.update(visible=seleccion in ("ligero", "ambos")),
            gr.update(visible=seleccion in ("alternativo", "ambos")),
        )

    with gr.Blocks(title="Comparador de generadores de imágenes") as demo:
        gr.Markdown("# Comparador de generación de imágenes")
        gr.Markdown(
            "Ambos modelos usan el mismo texto, pero cada uno tiene sus propios pasos. "
            "Se ejecutan en orden y los tiempos no incluyen la carga inicial."
        )
        texto = gr.Textbox(label="Texto en inglés", lines=2)
        seleccion = gr.Radio(
            choices=[("Tiny-SD · ligero", "ligero"), ("SDXL-Turbo · alternativo", "alternativo"),
                     ("Comparar ambos", "ambos")],
            value="ligero", label="Modelo",
        )
        with gr.Row():
            pasos_ligero = gr.Slider(minimum=10, maximum=25, value=15, step=5, label="Pasos · Tiny-SD")
            pasos_alternativo = gr.Slider(
                minimum=1, maximum=4, value=2, step=1, label="Pasos · SDXL-Turbo", visible=False,
            )
        boton = gr.Button("Generar", variant="primary")
        gr.Examples(
            examples=[
                ["A wooden chair, centered and fully visible"],
                ["A small stone statue, centered and fully visible"],
            ],
            inputs=texto,
        )
        with gr.Row():
            with gr.Column() as panel_ligero:
                resultado_ligero = gr.Image(label="Imagen · Tiny-SD", type="pil", interactive=False)
                tiempo_ligero = gr.Textbox(label="Tiempo · Tiny-SD", interactive=False)
            with gr.Column(visible=False) as panel_alternativo:
                resultado_alternativo = gr.Image(label="Imagen · SDXL-Turbo", type="pil", interactive=False)
                tiempo_alternativo = gr.Textbox(label="Tiempo · SDXL-Turbo", interactive=False)
        resultados = [resultado_ligero, tiempo_ligero, resultado_alternativo, tiempo_alternativo]
        seleccion.change(
            ajustar, seleccion,
            [panel_ligero, panel_alternativo, *resultados, pasos_ligero, pasos_alternativo],
        )
        boton.click(ejecutar, [texto, seleccion, pasos_ligero, pasos_alternativo], resultados)

    return demo


if __name__ == "__main__":
    from controladores.generacion import generar_ligero, generar_medio

    crear_vista(generar_medio, generar_ligero).launch()
