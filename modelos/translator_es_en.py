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
    tokenizer, modelo = cargar_traductor(modelo_id, dispositivo)
    if dispositivo == "cuda":
        torch.cuda.synchronize()
    inicio = time.perf_counter()
    entradas = tokenizer(texto, return_tensors="pt").to(dispositivo)
    opciones = {"max_new_tokens": 128}
    if modelo_id == MOD_NLLB:
        opciones["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids("eng_Latn")

    with torch.inference_mode():
        resultado = modelo.generate(**entradas, **opciones)
    traduccion = tokenizer.batch_decode(resultado, skip_special_tokens=True)[0].strip()

    if dispositivo == "cuda":
        torch.cuda.synchronize()
    tiempo = f"{time.perf_counter() - inicio:.3f} s ({dispositivo.upper()})"
    return traduccion, tiempo