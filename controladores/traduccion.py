"""Prepara las llamadas a los traductores."""

import gradio as gr
import torch

from modelos.translator_es_en import MOD_NLLB, MOD_OPUS, ejecutar_traduccion


def traducir(texto, modelo_id):
    """Valida el texto, selecciona el dispositivo y ejecuta el modelo elegido."""
    if not texto or not texto.strip():
        raise gr.Error("Escribe un texto para traducir.")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    return ejecutar_traduccion(texto, modelo_id, dispositivo)


def traducir_opus(texto):
    """Traduce del español al inglés con OPUS-MT."""
    return traducir(texto, MOD_OPUS)


def traducir_nllb(texto):
    """Traduce del español al inglés con NLLB."""
    return traducir(texto, MOD_NLLB)


if __name__ == "__main__":
    from vistas.traduccion import crear_vista

    crear_vista(traducir_opus, traducir_nllb).launch()
