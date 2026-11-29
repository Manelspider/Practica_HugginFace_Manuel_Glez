"""Profundia: de una idea a su imagen y su profundidad, etapa por etapa."""

from html import escape
import gradio as gr

from controladores.pipeline import NOMBRES_ETAPAS, seguir_pipeline
from vistas.reloj import DETENER_RELOJ, INICIAR_RELOJ

TEMA = gr.themes.Soft(
    primary_hue="red", secondary_hue="rose", neutral_hue="zinc",
    font=("ui-sans-serif", "system-ui", "sans-serif"),
)

ICONOS = {"espera": "○", "curso": "●", "listo": "✓", "omitida": "–"}
ETIQUETAS = {"espera": "En espera", "omitida": "No seleccionada"}

AJUSTES_PASOS = {
    "ligero": {"minimum": 10, "maximum": 25, "value": 15, "step": 5, "label": "Pasos de generación · Tiny-SD"},
    "complejo": {"minimum": 1, "maximum": 4, "value": 2, "step": 1, "label": "Pasos de generación · SDXL-Turbo"},
}

INICIO = '<div class="espera">Elige las etapas, escribe tu idea y pulsa «Crear». Aquí verás el avance.</div>'


def dibujar_progreso(progreso):
    """Convierte el estado de las etapas en HTML para la franja de avance."""
    if progreso["aviso"]:
        return f'<div class="aviso">⚠ {escape(progreso["aviso"])}</div>'

    tarjetas = []
    for fila in progreso["filas"]:
        estado = fila["estado"]
        detalle = ETIQUETAS.get(estado, fila["detalle"])
        if estado == "curso":
            detalle = f"En curso · {detalle}"
        tarjetas.append(
            f'<div class="paso {estado}"><span class="icono">{ICONOS[estado]}</span>'
            f'<div><b>{escape(fila["nombre"])}</b><small>{escape(detalle)}</small></div></div>'
        )
    return (
        f'<div class="pasos">{"".join(tarjetas)}</div>'
        f'<div class="total">Procesamiento en el servidor: {escape(progreso["total"])}</div>'
    )


def actualizar_vista(idea, referencia, etapas, modo, pasos):
    """Publica los avances sin reenviar imágenes que no han cambiado."""
    anteriores = None
    for resultado in seguir_pipeline(idea, referencia, etapas, modo, pasos):
        progreso = dibujar_progreso(resultado[4])
        if anteriores is None:
            yield (*resultado[:4], progreso)
        else:
            cambios = [
                valor if valor is not anterior else gr.skip()
                for valor, anterior in zip(resultado[:4], anteriores[:4])
            ]
            yield (*cambios, progreso)
        anteriores = resultado


def adaptar_interfaz(etapas):
    """Muestra las entradas y los resultados de las etapas elegidas."""
    etapas = set(etapas or [])
    traduce = 1 in etapas
    necesita_imagen = bool(etapas & {3, 4}) and 2 not in etapas
    idea = gr.update(
        visible=bool(etapas & {1, 2}),
        label="Tu idea en español" if traduce else "Texto en inglés para crear la imagen",
    )
    return (
        idea,
        gr.update(open=necesita_imagen),
        gr.update(visible=2 in etapas),
        gr.update(visible=2 in etapas),
        gr.update(visible=4 in etapas),
        gr.update(visible=4 in etapas),
        gr.update(
            visible=bool(etapas & {1, 2}),
            label="Texto usado para crear la imagen · inglés" if 2 in etapas else "Traducción al inglés",
        ),
        gr.update(visible=3 in etapas),
    )


def ajustar_pasos(modo):
    """Cambia el rango de pasos según el generador del modo elegido."""
    return gr.update(**AJUSTES_PASOS[modo])


with gr.Blocks(title="Profundia") as demo:
    gr.HTML("""
        <div class="hero">
            <div class="marca">Profundi<span>a</span></div>
            <p>Crea bocetos para comunicar ideas del ayuntamiento y explora su profundidad.
            Usa las cuatro etapas o solo las que necesites.</p>
        </div>
    """)

    with gr.Row():
        with gr.Column(scale=4, min_width=330, elem_classes="panel"):
            gr.Markdown("### 1 · Prepara tu recorrido")
            etapas = gr.CheckboxGroup(
                choices=[(f"{n} · {nombre}", n) for n, nombre in NOMBRES_ETAPAS.items()],
                value=list(NOMBRES_ETAPAS),
                label="Etapas que quieres ejecutar",
                info="Puedes elegir cualquier combinación: solo la 1, solo la 3, de la 1 a la 3 o todas.",
            )
            idea = gr.Textbox(
                label="Tu idea en español", lines=3,
                placeholder="Por ejemplo: una torre medieval bajo un cielo estrellado",
            )
            with gr.Accordion("Imagen propia · opcional", open=False) as caja_imagen:
                gr.Markdown(
                    "Al crear una imagen, BLIP describe esta referencia y añade su descripción al texto; "
                    "no copia directamente la imagen. Si no creas una imagen, se analiza la subida.",
                    elem_classes="hint",
                )
                referencia = gr.Image(label="Imagen", type="pil")
            modo = gr.Radio(
                choices=[("Ligero · modelos más pequeños", "ligero"), ("Complejo · modelos alternativos", "complejo")],
                value="ligero", label="Modelos",
            )
            pasos = gr.Slider(**AJUSTES_PASOS["ligero"])
            boton = gr.Button("Crear", variant="primary", size="lg")
            gr.Examples(
                examples=[
                    ["Un monumento futurista en la plaza del pueblo"],
                    ["Una silla ergonómica de madera minimalista"],
                    ["Una torre medieval bajo un cielo estrellado"],
                ],
                inputs=[idea], label="Prueba una idea",
            )

        with gr.Column(scale=7, min_width=330, elem_classes="panel"):
            gr.Markdown("### 2 · Sigue el avance y mira el resultado")
            progreso = gr.HTML(INICIO)
            gr.HTML(
                '<div class="espera-total">Tiempo total de espera '
                '<strong id="valor-espera-total">—</strong></div>'
            )
            gr.Markdown(
                "La espera total comienza al pulsar Crear e incluye la cola y la carga de modelos. "
                "El tiempo final de cada etapa solo mide su inferencia.",
                elem_classes="hint",
            )
            with gr.Row():
                imagen = gr.Image(label="Imagen creada", type="pil", interactive=False)
                profundidad = gr.Image(label="Profundidad relativa", type="pil", interactive=False)
            aviso_profundidad = gr.Markdown("El mapa no es una malla ni un modelo 3D.", elem_classes="hint")
            prompt = gr.Textbox(label="Texto usado para crear la imagen · inglés", lines=2, interactive=False)
            descripcion = gr.Textbox(label="Descripción de la imagen · inglés", lines=2, interactive=False)

    etapas.change(
        adaptar_interfaz,
        etapas,
        [idea, caja_imagen, pasos, imagen, profundidad, aviso_profundidad, prompt, descripcion],
    )
    modo.change(ajustar_pasos, modo, pasos)
    ejecucion = boton.click(
        fn=actualizar_vista,
        inputs=[idea, referencia, etapas, modo, pasos],
        outputs=[prompt, descripcion, imagen, profundidad, progreso],
        show_progress="hidden",
        trigger_mode="once",
        js=INICIAR_RELOJ,
    )
    ejecucion.then(fn=None, js=DETENER_RELOJ, queue=False, show_progress="hidden")
    ejecucion.failure(fn=None, js=DETENER_RELOJ, queue=False, show_progress="hidden")
