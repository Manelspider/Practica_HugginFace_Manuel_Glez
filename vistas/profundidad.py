"""Vista de comparación de modelos de profundidad."""

# Al ejecutar este archivo directamente, Python no añade la raíz del proyecto.
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from controladores.comparacion import comparar
from vistas.comparacion import ajustar_resultados


def crear_vista(estimar_profundidad_medio, estimar_profundidad_ligero):
    """Construye una vista con una imagen común para ambos modelos."""

    def ejecutar(imagen, seleccion):
        yield from comparar(
            seleccion, estimar_profundidad_ligero, estimar_profundidad_medio, (imagen,), (imagen,),
        )

    with gr.Blocks(title="Comparador de profundidad") as demo:
        gr.Markdown("# Comparador de profundidad")
        gr.Markdown(
            "El resultado es un mapa de profundidad relativa, no una malla 3D. "
            "Los tiempos no incluyen la carga inicial del modelo."
        )
        imagen = gr.Image(label="Imagen de entrada", type="pil")
        seleccion = gr.Radio(
            choices=[("Depth Anything V2 Small · ligero", "ligero"),
                     ("Depth Anything V2 Base · alternativo", "alternativo"),
                     ("Comparar ambos", "ambos")],
            value="ligero", label="Modelo",
        )
        boton = gr.Button("Estimar profundidad", variant="primary")
        with gr.Row():
            with gr.Column() as panel_ligero:
                resultado_ligero = gr.Image(label="Profundidad · Small", type="pil", interactive=False)
                tiempo_ligero = gr.Textbox(label="Tiempo · Small", interactive=False)
            with gr.Column(visible=False) as panel_alternativo:
                resultado_alternativo = gr.Image(label="Profundidad · Base", type="pil", interactive=False)
                tiempo_alternativo = gr.Textbox(label="Tiempo · Base", interactive=False)
        resultados = [resultado_ligero, tiempo_ligero, resultado_alternativo, tiempo_alternativo]
        seleccion.change(ajustar_resultados, seleccion, [panel_ligero, panel_alternativo, *resultados])
        boton.click(ejecutar, [imagen, seleccion], resultados)

    return demo


if __name__ == "__main__":
    from controladores.profundidad import estimar_profundidad_ligero, estimar_profundidad_medio

    crear_vista(estimar_profundidad_medio, estimar_profundidad_ligero).launch()
