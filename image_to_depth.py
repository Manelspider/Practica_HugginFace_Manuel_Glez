"""Fase 4: estimación de profundidad relativa con Depth Anything V2."""

import gc
import time
from threading import Lock

import gradio as gr
import torch
from transformers import pipeline

MOD_MEDIO = "depth-anything/Depth-Anything-V2-Base-hf"
MOD_LIGERO = "depth-anything/Depth-Anything-V2-Small-hf"

# El bloqueo protege la carga y el uso del único modelo de profundidad.
_bloqueo_modelo = Lock()
_modelo_actual = None
_pipeline = None


def _cargar_modelo(modelo_id, dispositivo):
    """Carga el modelo pedido o reutiliza el que ya está en memoria.

    Al cambiar de modelo se libera el anterior. Transformers recibe 0 para
    la primera GPU CUDA o -1 para usar la CPU.
    """
    global _modelo_actual, _pipeline

    clave = (modelo_id, dispositivo)
    if _modelo_actual == clave:
        return _pipeline

    _pipeline = _modelo_actual = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pipe = pipeline(
        "depth-estimation",
        model=modelo_id,
        device=0 if dispositivo == "cuda" else -1,
    )
    _pipeline, _modelo_actual = pipe, clave
    return pipe


def ejecutar_profundidad(imagen_pil, modelo_id):
    """Devuelve el mapa de profundidad relativa y el tiempo de inferencia.

    El mapa es una imagen 2D, no una malla 3D. La carga inicial queda fuera
    del tiempo medido y una imagen ausente produce un error de Gradio.
    """
    if imagen_pil is None:
        raise gr.Error("Selecciona una imagen para estimar la profundidad.")

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    with _bloqueo_modelo:
        pipe = _cargar_modelo(modelo_id, dispositivo)
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        inicio = time.perf_counter()
        mapa = pipe(imagen_pil.convert("RGB"))["depth"]
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        tiempo = f"{time.perf_counter() - inicio:.3f} s ({dispositivo.upper()})"

    return mapa, tiempo


def estimar_profundidad_medio(imagen_pil):
    """Estima la profundidad con Depth Anything V2 Base."""
    return ejecutar_profundidad(imagen_pil, MOD_MEDIO)


def estimar_profundidad_ligero(imagen_pil):
    """Estima la profundidad con Depth Anything V2 Small."""
    return ejecutar_profundidad(imagen_pil, MOD_LIGERO)


if __name__ == "__main__":
    from vistas.profundidad import crear_vista

    crear_vista(estimar_profundidad_medio, estimar_profundidad_ligero).launch()
