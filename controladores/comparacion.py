"""Coordinación de las comparativas de modelos."""

import gradio as gr


def comparar(seleccion, ligero, alternativo, argumentos_ligero, argumentos_alternativo):
    """Ejecuta los modelos elegidos en orden y muestra cada resultado al terminar."""
    if seleccion not in ("ligero", "alternativo", "ambos"):
        raise gr.Error("Selecciona un modelo o la comparación.")

    resultados = [None, None, None, None]
    yield tuple(resultados)
    if seleccion in ("ligero", "ambos"):
        resultados[0:2] = ligero(*argumentos_ligero)
        yield tuple(resultados)
    if seleccion in ("alternativo", "ambos"):
        resultados[2:4] = alternativo(*argumentos_alternativo)
        yield tuple(resultados)
