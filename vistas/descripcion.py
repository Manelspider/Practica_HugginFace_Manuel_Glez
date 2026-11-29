"""Vista de comparación de modelos de descripción."""

# Al ejecutar este archivo directamente, Python no añade la raíz del proyecto.
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr

from controladores.comparacion import comparar
from vistas.comparacion import ajustar_resultados


def crear_vista(clasificar_medio, clasificar_ligero):
    """Construye una vista con una imagen común para los dos modelos BLIP."""

    def ejecutar(imagen, seleccion):
        yield from comparar(seleccion, clasificar_ligero, clasificar_medio, (imagen,), (imagen,))

    with gr.Blocks(title="Comparador de descripción de imágenes") as demo:
        gr.Markdown("# Comparador de descripción de imágenes")
        gr.Markdown("La descripción está en inglés. Los tiempos no incluyen la carga inicial del modelo.")
        imagen = gr.Image(label="Imagen de entrada", type="pil")
        seleccion = gr.Radio(
            choices=[("BLIP Base · ligero", "ligero"), ("BLIP Large · alternativo", "alternativo"),
                     ("Comparar ambos", "ambos")],
            value="ligero", label="Modelo",
        )
        boton = gr.Button("Describir", variant="primary")
        with gr.Row():
            with gr.Column() as panel_ligero:
                resultado_ligero = gr.Textbox(label="Descripción · BLIP Base", interactive=False)
                tiempo_ligero = gr.Textbox(label="Tiempo · BLIP Base", interactive=False)
            with gr.Column(visible=False) as panel_alternativo:
                resultado_alternativo = gr.Textbox(label="Descripción · BLIP Large", interactive=False)
                tiempo_alternativo = gr.Textbox(label="Tiempo · BLIP Large", interactive=False)
        resultados = [resultado_ligero, tiempo_ligero, resultado_alternativo, tiempo_alternativo]
        seleccion.change(ajustar_resultados, seleccion, [panel_ligero, panel_alternativo, *resultados])
        boton.click(ejecutar, [imagen, seleccion], resultados)

    return demo


if __name__ == "__main__":
    from controladores.descripcion import clasificar_ligero, clasificar_medio

    crear_vista(clasificar_medio, clasificar_ligero).launch()
