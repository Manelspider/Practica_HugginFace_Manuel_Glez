"""Prepara las llamadas a los generadores de imágenes."""

import gradio as gr
import torch

from modelos.text_to_image import MOD_LIGERO, MOD_MEDIO, ejecutar_generacion


def generar(texto, pasos, modelo_id, guidance_scale):
    """Valida el texto y ejecuta el generador en CUDA o CPU."""
    if not texto or not texto.strip():
        raise gr.Error("Escribe un texto para generar la imagen.")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    return ejecutar_generacion(texto, pasos, modelo_id, dispositivo, guidance_scale)


def generar_medio(prompt_en, pasos=2):
    """Genera con SDXL-Turbo y sus ajustes de pasos y guía."""
    return generar(prompt_en, pasos, MOD_MEDIO, guidance_scale=0.0)


def generar_ligero(prompt_en, pasos=15):
    """Genera con Tiny-SD y sus ajustes de pasos y guía."""
    return generar(prompt_en, pasos, MOD_LIGERO, guidance_scale=7.5)


if __name__ == "__main__":
    from vistas.generacion import crear_vista

    crear_vista(generar_medio, generar_ligero).launch()
