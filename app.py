import time
import gradio as gr

# 1. Importamos tus 4 módulos con sus nombres actuales
from translator_es_en import traducir_tencent, traducir_qwen
from text_to_image import generar_medio, generar_ligero
from image_to_3D import esquematizar_medio, esquematizar_ligero
from clasificator import clasificar_medio, clasificar_ligero


# 2. Pipeline adaptable (con o sin imagen previa)
def ejecutar_pipeline(idea_es, img_referencia, pasos, modo_complejo):
    if not idea_es or not idea_es.strip():
        return "", "", None, None, "Escribe una idea para empezar."

    t_inicio = time.time()

    if modo_complejo:
        fn_trad, fn_img, fn_3d, fn_ctx = traducir_tencent, generar_medio, esquematizar_medio, clasificar_medio
    else:
        fn_trad, fn_img, fn_3d, fn_ctx = traducir_qwen, generar_ligero, esquematizar_ligero, clasificar_ligero

    # PASO A: Traducción de la idea en español -> inglés
    prompt_en, t_trad = fn_trad(idea_es)

    # PASO B: ¿Hay imagen previa?
    if img_referencia is not None:
        # Extraemos el contexto de la imagen previa y lo unimos al prompt de generación
        contexto_visual, t_ctx = fn_ctx(img_referencia)
        prompt_final = f"{prompt_en}, inspired by {contexto_visual.lower()}"
        origen_ctx = "Imagen previa"
    else:
        # Si no hay imagen previa, seguimos directamente con el prompt traducido
        prompt_final = prompt_en
        origen_ctx = "Boceto generado"

    # PASO C: Generación de diseño 2D
    img_2d, t_img = fn_img(prompt_final, pasos)

    # PASO D: Esquematizado 3D (Mapa de profundidad)
    mapa_3d, t_3d = fn_3d(img_2d)

    # Si no hubo imagen previa al principio, sacamos ahora el contexto/categoría del boceto generado
    if img_referencia is None:
        contexto_visual, t_ctx = fn_ctx(img_2d)

    # Desglose de tiempos
    t_total = time.time() - t_inicio
    tiempos = (
        f"• Traducción (ES→EN):        {t_trad}\n"
        f"• Contexto ({origen_ctx}): {t_ctx}\n"
        f"• Diseño 2D:                 {t_img}\n"
        f"• Esquema 3D:                {t_3d}\n"
        f"───────────────────────────────────────\n"
        f"TOTAL GLOBAL:                {t_total:.3f} s"
    )

    return prompt_final, contexto_visual, img_2d, mapa_3d, tiempos


def lanzar_complejo(idea, img_ref, pasos):
    return ejecutar_pipeline(idea, img_ref, pasos, modo_complejo=True)


def lanzar_ligero(idea, img_ref, pasos):
    return ejecutar_pipeline(idea, img_ref, pasos, modo_complejo=False)


# 3. Interfaz limpia en Gradio
with gr.Blocks(title="Estudio de Diseño y Esquematizado 3D") as demo:
    gr.Markdown("# Estudio de Diseño y Esquematizado 3D (Pipeline Adaptativo)")

    # --- PESTAÑA 1: MODO COMPLEJO ---
    with gr.Tab("Modo Complejo (Alta Calidad)"):
        with gr.Row():
            with gr.Column(scale=1):
                in_idea_c = gr.Textbox(label="1. Idea en Español (Obligatoria)", placeholder="Describe tu diseño...", lines=2)
                in_ref_c = gr.Image(label="2. Imagen previa de referencia (Opcional)", type="pil")
                in_pasos_c = gr.Slider(1, 4, value=2, step=1, label="Pasos de imagen (SDXL-Turbo)")
                btn_c = gr.Button("Generar Proyecto Completo", variant="primary")
                gr.Examples(
                    examples=[
                        ["Un monumento futurista en la plaza del pueblo", None, 2],
                        ["Una torre medieval bajo un cielo estrellado", None, 3]
                    ],
                    inputs=[in_idea_c, in_ref_c, in_pasos_c]
                )

            with gr.Column(scale=2):
                with gr.Row():
                    out_img_c = gr.Image(label="Boceto 2D Generado", type="pil")
                    out_3d_c = gr.Image(label="Esquema Relieve 3D", type="pil")
                with gr.Row():
                    out_trad_c = gr.Textbox(label="Prompt Final (EN)", lines=2)
                    out_ctx_c = gr.Textbox(label="Categoría / Contexto Detectado", lines=2)
                    out_time_c = gr.Textbox(label="Tiempos de Ejecución", lines=6)

        btn_c.click(
            fn=lanzar_complejo,
            inputs=[in_idea_c, in_ref_c, in_pasos_c],
            outputs=[out_trad_c, out_ctx_c, out_img_c, out_3d_c, out_time_c]
        )

    # --- PESTAÑA 2: MODO LIGERO ---
    with gr.Tab("Modo Ligero (Rápido / Poca VRAM)"):
        with gr.Row():
            with gr.Column(scale=1):
                in_idea_l = gr.Textbox(label="1. Idea en Español (Obligatoria)", placeholder="Describe tu diseño...", lines=2)
                in_ref_l = gr.Image(label="2. Imagen previa de referencia (Opcional)", type="pil")
                in_pasos_l = gr.Slider(10, 25, value=15, step=5, label="Pasos de imagen (Tiny-SD)")
                btn_l = gr.Button("Generar Proyecto Rápido", variant="primary")
                gr.Examples(
                    examples=[
                        ["Un monumento futurista en la plaza del pueblo", None, 15],
                        ["Una silla ergonómica de madera minimalista", None, 15]
                    ],
                    inputs=[in_idea_l, in_ref_l, in_pasos_l]
                )

            with gr.Column(scale=2):
                with gr.Row():
                    out_img_l = gr.Image(label="Boceto 2D Generado", type="pil")
                    out_3d_l = gr.Image(label="Esquema Relieve 3D", type="pil")
                with gr.Row():
                    out_trad_l = gr.Textbox(label="Prompt Final (EN)", lines=2)
                    out_ctx_l = gr.Textbox(label="Categoría / Contexto Detectado", lines=2)
                    out_time_l = gr.Textbox(label="Tiempos de Ejecución", lines=6)

        btn_l.click(
            fn=lanzar_ligero,
            inputs=[in_idea_l, in_ref_l, in_pasos_l],
            outputs=[out_trad_l, out_ctx_l, out_img_l, out_3d_l, out_time_l]
        )

if __name__ == "__main__":
    demo.launch()