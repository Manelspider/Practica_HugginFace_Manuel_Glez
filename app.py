import time
import gradio as gr

# 1. Importamos las funciones usando los nombres exactos de tus archivos en VS Code
from translator_es_en import traducir_tencent, traducir_qwen
from text_to_image import generar_medio, generar_ligero
from image_to_3D import esquematizar_medio, esquematizar_ligero
from clasificator import clasificar_medio, clasificar_ligero


# 2. Función orquestadora que pasa la salida de un archivo a la entrada del siguiente
def ejecutar_pipeline(idea_es, categorias_str, pasos, modo_complejo):
    if not idea_es or not idea_es.strip():
        return "", None, None, {}, "Escribe una idea para empezar."

    t_inicio = time.time()

    if modo_complejo:
        fn_f1, fn_f2, fn_f3, fn_f4 = traducir_tencent, generar_medio, esquematizar_medio, clasificar_medio
    else:
        fn_f1, fn_f2, fn_f3, fn_f4 = traducir_qwen, generar_ligero, esquematizar_ligero, clasificar_ligero

    # Fase 1 -> devuelve texto en inglés
    prompt_en, t_f1 = fn_f1(idea_es)

    # Fase 2 -> recibe prompt_en y devuelve imagen PIL
    img_2d, t_f2 = fn_f2(prompt_en, pasos)

    # Fase 3 -> recibe img_2d y devuelve mapa de profundidad PIL
    mapa_3d, t_f3 = fn_f3(img_2d)

    # Fase 4 -> recibe prompt_en y categorías, devuelve diccionario de probabilidades
    puntuaciones, t_f4 = fn_f4(prompt_en, categorias_str)

    # Cronómetro desglosado
    t_total = time.time() - t_inicio
    tiempos = (
        f"• Fase 1 (Traducción):   {t_f1}\n"
        f"• Fase 2 (Diseño 2D):    {t_f2}\n"
        f"• Fase 3 (Esquema 3D):   {t_f3}\n"
        f"• Fase 4 (Clasificador): {t_f4}\n"
        f"─────────────────────────────\n"
        f"TOTAL GLOBAL:            {t_total:.3f} s"
    )

    return prompt_en, img_2d, mapa_3d, puntuaciones, tiempos


# 3. Funciones puente para cada pestaña
def lanzar_complejo(idea, categorias, pasos):
    return ejecutar_pipeline(idea, categorias, pasos, modo_complejo=True)


def lanzar_ligero(idea, categorias, pasos):
    return ejecutar_pipeline(idea, categorias, pasos, modo_complejo=False)


# 4. Interfaz visual de Gradio (dos pestañas limpias sin sobrecarga)
categorias_base = "Architecture, Monument, Vehicle, Furniture, Product Design, Digital Art"

with gr.Blocks(title="Estudio de Diseño y Esquematizado 3D") as demo:
    gr.Markdown("# Estudio de Diseño y Esquematizado 3D (Pipeline Modular)")

    # --- PESTAÑA 1: MODO COMPLEJO ---
    with gr.Tab("Modo Complejo (Alta Calidad)"):
        with gr.Row():
            with gr.Column(scale=1):
                in_idea_c = gr.Textbox(label="1. Idea en Español", placeholder="Describe tu diseño...", lines=2)
                in_cat_c = gr.Textbox(label="2. Categorías (en inglés)", value=categorias_base)
                in_pasos_c = gr.Slider(1, 4, value=2, step=1, label="Pasos de imagen (SDXL-Turbo)")
                btn_c = gr.Button("Generar Proyecto Completo", variant="primary")
                gr.Examples(
                    examples=[
                        ["Un monumento futurista en la plaza del ayuntamiento de Monzalbarba", categorias_base, 2],
                        ["Una torre medieval de ladrillo bajo un cielo estrellado", categorias_base, 3]
                    ],
                    inputs=[in_idea_c, in_cat_c, in_pasos_c]
                )

            with gr.Column(scale=2):
                with gr.Row():
                    out_img_c = gr.Image(label="Fase 2: Boceto 2D", type="pil")
                    out_3d_c = gr.Image(label="Fase 3: Esquema Relieve 3D", type="pil")
                with gr.Row():
                    out_trad_c = gr.Textbox(label="Fase 1: Prompt Traducido (EN)")
                    out_clas_c = gr.Label(label="Fase 4: Categoría Detectada", num_top_classes=3)
                    out_time_c = gr.Textbox(label="Tiempos de Ejecución", lines=6)

        btn_c.click(
            fn=lanzar_complejo,
            inputs=[in_idea_c, in_cat_c, in_pasos_c],
            outputs=[out_trad_c, out_img_c, out_3d_c, out_clas_c, out_time_c]
        )

    # --- PESTAÑA 2: MODO LIGERO ---
    with gr.Tab("Modo Ligero (Rápido / Poca VRAM)"):
        with gr.Row():
            with gr.Column(scale=1):
                in_idea_l = gr.Textbox(label="1. Idea en Español", placeholder="Describe tu diseño...", lines=2)
                in_cat_l = gr.Textbox(label="2. Categorías (en inglés)", value=categorias_base)
                in_pasos_l = gr.Slider(10, 25, value=15, step=5, label="Pasos de imagen (Tiny-SD)")
                btn_l = gr.Button("Generar Proyecto Rápido", variant="primary")
                gr.Examples(
                    examples=[
                        ["Un monumento futurista en la plaza del ayuntamiento de Monzalbarba", categorias_base, 15],
                        ["Una silla ergonómica de madera con líneas minimalistas", categorias_base, 15]
                    ],
                    inputs=[in_idea_l, in_cat_l, in_pasos_l]
                )

            with gr.Column(scale=2):
                with gr.Row():
                    out_img_l = gr.Image(label="Fase 2: Boceto 2D", type="pil")
                    out_3d_l = gr.Image(label="Fase 3: Esquema Relieve 3D", type="pil")
                with gr.Row():
                    out_trad_l = gr.Textbox(label="Fase 1: Prompt Traducido (EN)")
                    out_clas_l = gr.Label(label="Fase 4: Categoría Detectada", num_top_classes=3)
                    out_time_l = gr.Textbox(label="Tiempos de Ejecución", lines=6)

        btn_l.click(
            fn=lanzar_ligero,
            inputs=[in_idea_l, in_cat_l, in_pasos_l],
            outputs=[out_trad_l, out_img_l, out_3d_l, out_clas_l, out_time_l]
        )

if __name__ == "__main__":
    demo.launch()