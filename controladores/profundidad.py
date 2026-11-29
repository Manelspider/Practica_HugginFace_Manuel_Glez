"""Prepara las llamadas a los modelos de profundidad."""

import gradio as gr

from modelos.image_to_depth import MOD_LIGERO, MOD_MEDIO, ejecutar_profundidad


def estimar_profundidad(imagen_pil, modelo_id):
    """Valida la imagen y solicita un mapa de profundidad relativa."""
    if imagen_pil is None:
        raise gr.Error("Selecciona una imagen para estimar la profundidad.")
    return ejecutar_profundidad(imagen_pil, modelo_id)


def estimar_profundidad_medio(imagen_pil):
    """Estima la profundidad con Depth Anything V2 Base."""
    return estimar_profundidad(imagen_pil, MOD_MEDIO)


def estimar_profundidad_ligero(imagen_pil):
    """Estima la profundidad con Depth Anything V2 Small."""
    return estimar_profundidad(imagen_pil, MOD_LIGERO)


if __name__ == "__main__":
    from vistas.profundidad import crear_vista

    crear_vista(estimar_profundidad_medio, estimar_profundidad_ligero).launch()
