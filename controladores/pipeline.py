"""Coordinación de las cuatro etapas de Profundia."""

import time
from concurrent.futures import ThreadPoolExecutor, wait

from controladores.traduccion import traducir_nllb, traducir_opus
from controladores.generacion import generar_medio, generar_ligero
from controladores.profundidad import estimar_profundidad_ligero, estimar_profundidad_medio
from controladores.descripcion import clasificar_medio, clasificar_ligero

NOMBRES_ETAPAS = {1: "Traducir", 2: "Crear imagen", 3: "Describir", 4: "Profundidad"}

# Cada modo asocia el número de etapa con su función de modelo.
MODELOS = {
    "ligero": {
        1: traducir_opus,
        2: generar_ligero,
        3: clasificar_ligero,
        4: estimar_profundidad_ligero,
    },
    "complejo": {
        1: traducir_nllb,
        2: generar_medio,
        3: clasificar_medio,
        4: estimar_profundidad_medio,
    },
}


def validar_etapas(idea, referencia, etapas):
    """Devuelve un aviso si faltan datos para las etapas elegidas, o ``None``.

    Las etapas 1 y 2 necesitan texto. Las etapas 3 y 4 necesitan una imagen:
    la que crea la etapa 2 o, si no se ejecuta, la imagen subida por la persona.
    """
    if not etapas:
        return "Elige al menos una etapa."
    if etapas & {1, 2} and not (idea and idea.strip()):
        return "Escribe un texto para las etapas de traducción o creación de imagen."
    if etapas & {3, 4} and 2 not in etapas and referencia is None:
        return "Añade una imagen para poder describirla o estimar su profundidad."
    return None


def _crear_filas(etapas, con_referencia):
    """Crea el estado visible de cada etapa antes de empezar.

    Si hay una imagen de referencia y se va a crear una imagen, se añade una
    fila para describir esa referencia antes de la generación.
    """
    filas = {}
    for etapa, nombre in NOMBRES_ETAPAS.items():
        if etapa == 2 and con_referencia and 2 in etapas:
            filas["ref"] = {"nombre": "Referencia · Describir", "estado": "espera", "detalle": ""}
        filas[etapa] = {
            "nombre": f"{etapa} · {nombre}",
            "estado": "espera" if etapa in etapas else "omitida",
            "detalle": "",
        }
    return filas


def seguir_pipeline(idea, referencia, etapas, modo, pasos):
    """Ejecuta las etapas elegidas y emite el avance en cuanto cambia.

    Las etapas se ejecutan en orden. Cada avance contiene el texto, la
    descripción, la imagen, el mapa y el estado de las etapas. El hilo permite
    actualizar el contador mientras trabaja el modelo; no ejecuta las etapas en
    paralelo. El contador incluye la carga; al terminar se muestra la inferencia.
    Una referencia se describe antes de crear la imagen o, si no se genera,
    se analiza directamente en las etapas 3 y 4.
    """
    etapas = set(etapas or [])
    aviso = validar_etapas(idea, referencia, etapas)
    if aviso:
        yield "", "", None, None, {"filas": [], "total": "", "aviso": aviso}
        return

    inicio = time.perf_counter()
    funciones = MODELOS[modo]
    filas = _crear_filas(etapas, referencia is not None)
    resultados = ["", "", None, None]

    def emitir():
        progreso = {
            "filas": [dict(fila) for fila in filas.values()],
            "total": f"{time.perf_counter() - inicio:.1f} s",
            "aviso": "",
        }
        return (*resultados, progreso)

    with ThreadPoolExecutor(max_workers=1) as executor:

        def ejecutar(clave, funcion, *argumentos):
            """Emite el contador cada 0,5 s y devuelve el resultado del modelo."""
            fila = filas[clave]
            fila["estado"] = "curso"
            comienzo = time.perf_counter()
            futuro = executor.submit(funcion, *argumentos)
            while True:
                fila["detalle"] = f"{time.perf_counter() - comienzo:.1f} s"
                yield emitir()
                terminados, _ = wait([futuro], timeout=0.5)
                if terminados:
                    break
            valor, tiempo = futuro.result()
            fila["estado"], fila["detalle"] = "listo", tiempo
            return valor

        texto = idea.strip() if idea else ""
        if 1 in etapas:
            texto = yield from ejecutar(1, funciones[1], idea)
            resultados[0] = texto
            yield emitir()

        imagen = referencia
        if 2 in etapas:
            if referencia is not None:
                contexto = yield from ejecutar("ref", funciones[3], referencia)
                texto = f"{texto}, inspired by {contexto.lower()}"
            resultados[0] = texto
            imagen = yield from ejecutar(2, funciones[2], texto, pasos)
            resultados[2] = imagen
            yield emitir()

        if 3 in etapas:
            resultados[1] = yield from ejecutar(3, funciones[3], imagen)
            yield emitir()

        if 4 in etapas:
            resultados[3] = yield from ejecutar(4, funciones[4], imagen)
            yield emitir()
