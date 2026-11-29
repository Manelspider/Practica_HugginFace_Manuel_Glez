"""Fase 3: descripción de imágenes en inglés mediante BLIP."""

import gc
import time
from threading import Lock

import torch
import gradio as gr
from transformers import BlipForConditionalGeneration, BlipProcessor

MOD_MEDIO = "Salesforce/blip-image-captioning-large"
MOD_LIGERO = "Salesforce/blip-image-captioning-base"

# El bloqueo protege la carga y el uso del único modelo BLIP en memoria.
_bloqueo_modelo = Lock()
_modelo_actual = None
_modelo = None
_procesador = None


def _cargar_modelo(modelo_id, dispositivo):
    """Carga BLIP y su procesador, o reutiliza los que están en memoria.

    Al cambiar de modelo se libera el anterior. CUDA utiliza precisión de
    16 bits para reducir el consumo de memoria.
    """
    global _modelo_actual, _modelo, _procesador

    clave = (modelo_id, dispositivo)
    if _modelo_actual == clave:
        return _procesador, _modelo

    _modelo_actual = _modelo = _procesador = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    procesador = BlipProcessor.from_pretrained(modelo_id)
    modelo = BlipForConditionalGeneration.from_pretrained(modelo_id)
    if dispositivo == "cuda":
        modelo = modelo.half()
    modelo = modelo.to(dispositivo)
    modelo.eval()
    _procesador, _modelo, _modelo_actual = procesador, modelo, clave
    return procesador, modelo


def ejecutar_etiquetado(imagen_pil, modelo_id):
    """Describe una imagen PIL y devuelve el texto en inglés y el tiempo.

    La imagen se convierte a RGB antes de procesarla; el tiempo no incluye
    la carga inicial del modelo. Una imagen ausente produce un error de Gradio.
    """
    if imagen_pil is None:
        raise gr.Error("Selecciona una imagen.")

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tipo_dato = torch.float16 if dispositivo == "cuda" else torch.float32
    with _bloqueo_modelo:
        procesador, modelo = _cargar_modelo(modelo_id, dispositivo)
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        inicio = time.perf_counter()
        entradas = procesador(images=imagen_pil.convert("RGB"), return_tensors="pt")
        entradas = entradas.to(device=dispositivo, dtype=tipo_dato)
        with torch.inference_mode():
            resultado = modelo.generate(**entradas, max_new_tokens=50)
        descripcion = procesador.batch_decode(resultado, skip_special_tokens=True)[0].strip()
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        tiempo = f"{time.perf_counter() - inicio:.3f} s ({dispositivo.upper()})"

    return descripcion, tiempo


def clasificar_medio(imagen_pil):
    """Describe la imagen con BLIP Large."""
    return ejecutar_etiquetado(imagen_pil, MOD_MEDIO)


def clasificar_ligero(imagen_pil):
    """Describe la imagen con BLIP Base."""
    return ejecutar_etiquetado(imagen_pil, MOD_LIGERO)


if __name__ == "__main__":
    from vistas.descripcion import crear_vista

    crear_vista(clasificar_medio, clasificar_ligero).launch()