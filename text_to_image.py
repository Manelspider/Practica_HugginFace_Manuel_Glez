"""Fase 2: generación de imágenes con SDXL-Turbo o Tiny-SD."""

import gc
import time
from threading import Lock

import torch
from diffusers import AutoPipelineForText2Image, StableDiffusionPipeline

MOD_MEDIO = "stabilityai/sdxl-turbo"
MOD_LIGERO = "segmind/tiny-sd"

# El bloqueo protege la carga y el uso del único generador en memoria.
_bloqueo_modelo = Lock()
_modelo_actual = None
_pipeline_actual = None


def _cargar_generador(modelo_id, dispositivo):
    """Carga el generador solicitado o reutiliza el que ya está en memoria.

    Al cambiar de modelo se libera el anterior para reducir el uso de memoria.
    CUDA utiliza precisión de 16 bits; CPU utiliza 32 bits.
    """
    global _modelo_actual, _pipeline_actual

    clave = (modelo_id, dispositivo)
    if _modelo_actual == clave:
        return _pipeline_actual

    _pipeline_actual = _modelo_actual = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tipo_dato = torch.float16 if dispositivo == "cuda" else torch.float32
    if modelo_id == MOD_MEDIO:
        pipe = AutoPipelineForText2Image.from_pretrained(
            modelo_id,
            torch_dtype=tipo_dato,
            variant="fp16" if dispositivo == "cuda" else None,
        )
    else:
        pipe = StableDiffusionPipeline.from_pretrained(modelo_id, torch_dtype=tipo_dato)

    _pipeline_actual = pipe.to(dispositivo)
    _modelo_actual = clave
    return _pipeline_actual


def ejecutar_generacion(prompt_en, pasos, modelo_id, dispositivo, guidance_scale):
    """Genera una imagen de 512 × 512 y devuelve la imagen y el tiempo.

    ``pasos`` controla las iteraciones de generación y ``guidance_scale`` la
    influencia del texto. El tiempo no incluye la carga inicial del modelo.
    """
    if not prompt_en or not prompt_en.strip():
        return None, "0.00 s"

    with _bloqueo_modelo:
        pipe = _cargar_generador(modelo_id, dispositivo)
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        inicio = time.perf_counter()
        imagen = pipe(
            prompt=prompt_en,
            num_inference_steps=int(pasos),
            guidance_scale=guidance_scale,
            height=512,
            width=512,
        ).images[0]
        if dispositivo == "cuda":
            torch.cuda.synchronize()
        tiempo = f"{time.perf_counter() - inicio:.3f} s ({dispositivo.upper()})"

    return imagen, tiempo


def generar_medio(prompt_en, pasos=2):
    """Genera con SDXL-Turbo y sus ajustes de pasos y guía."""
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    return ejecutar_generacion(prompt_en, pasos, MOD_MEDIO, dispositivo, guidance_scale=0.0)


def generar_ligero(prompt_en, pasos=15):
    """Genera con Tiny-SD y sus ajustes de pasos y guía."""
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    return ejecutar_generacion(prompt_en, pasos, MOD_LIGERO, dispositivo, guidance_scale=7.5)


if __name__ == "__main__":
    from vistas.generacion import crear_vista

    crear_vista(generar_medio, generar_ligero).launch()