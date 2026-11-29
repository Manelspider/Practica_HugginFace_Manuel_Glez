"""Fase 1: traducción de español a inglés con OPUS-MT o NLLB."""

import time
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MOD_OPUS = "Helsinki-NLP/opus-mt-es-en"
MOD_NLLB = "facebook/nllb-200-distilled-600M"


@lru_cache(maxsize=1)
def cargar_traductor(modelo_id, dispositivo):
    """Carga el tokenizador y el modelo en CPU o CUDA.

    La caché conserva el último traductor para no cargarlo en cada petición.
    NLLB necesita que se indique el idioma de entrada; OPUS ya es ES-EN.
    """
    if modelo_id == MOD_NLLB:
        tokenizer = AutoTokenizer.from_pretrained(modelo_id, src_lang="spa_Latn")
    else:
        tokenizer = AutoTokenizer.from_pretrained(modelo_id)

    modelo = AutoModelForSeq2SeqLM.from_pretrained(modelo_id)
    if dispositivo == "cuda":
        modelo = modelo.half()
    modelo = modelo.to(dispositivo)
    modelo.eval()
    return tokenizer, modelo


def ejecutar_traduccion(texto, modelo_id, dispositivo):
    """Traduce el texto y devuelve la traducción y el tiempo de inferencia.

    El tiempo no incluye la carga del modelo. En NLLB se fuerza el inglés
    como idioma de salida mediante el token ``eng_Latn``.
    """
    if not texto or not texto.strip():
        return "", "0.00 s"

    tokenizer, modelo = cargar_traductor(modelo_id, dispositivo)
    inicio = time.perf_counter()
    entradas = tokenizer(texto, return_tensors="pt").to(dispositivo)
    opciones = {"max_new_tokens": 128}
    if modelo_id == MOD_NLLB:
        opciones["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids("eng_Latn")

    with torch.inference_mode():
        resultado = modelo.generate(**entradas, **opciones)
    traduccion = tokenizer.batch_decode(resultado, skip_special_tokens=True)[0].strip()

    tiempo = f"{time.perf_counter() - inicio:.3f} s ({dispositivo.upper()})"
    return traduccion, tiempo


def traducir_opus(texto):
    """Traduce con OPUS-MT, usando CUDA si está disponible."""
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    return ejecutar_traduccion(texto, MOD_OPUS, dispositivo)


def traducir_nllb(texto):
    """Traduce con NLLB, usando CUDA si está disponible."""
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    return ejecutar_traduccion(texto, MOD_NLLB, dispositivo)


if __name__ == "__main__":
    from vistas.traduccion import crear_vista

    crear_vista(traducir_opus, traducir_nllb).launch()