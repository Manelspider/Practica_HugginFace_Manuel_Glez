"""Presentación compartida por las vistas de comparación."""

import gradio as gr


def ajustar_resultados(seleccion):
    """Muestra los paneles elegidos y borra resultados de la selección anterior."""
    return (
        gr.update(visible=seleccion in ("ligero", "ambos")),
        gr.update(visible=seleccion in ("alternativo", "ambos")),
        None, None, None, None,
    )
