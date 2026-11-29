"""Prepara las llamadas a los modelos de descripción."""

import gradio as gr

from modelos.clasificator import MOD_LIGERO, MOD_MEDIO, ejecutar_etiquetado


def describir(imagen_pil, modelo_id):
    """Valida la imagen y solicita su descripción en inglés."""
    if imagen_pil is None:
        raise gr.Error("Selecciona una imagen.")
    return ejecutar_etiquetado(imagen_pil, modelo_id)


def clasificar_medio(imagen_pil):
    """Describe la imagen con BLIP Large."""
    return describir(imagen_pil, MOD_MEDIO)


def clasificar_ligero(imagen_pil):
    """Describe la imagen con BLIP Base."""
    return describir(imagen_pil, MOD_LIGERO)


if __name__ == "__main__":
    from vistas.descripcion import crear_vista

    crear_vista(clasificar_medio, clasificar_ligero).launch()
