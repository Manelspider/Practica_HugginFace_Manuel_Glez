# Profundia

Profundia convierte una idea en una imagen y estima su profundidad.

1. **Traducir** la idea de español a inglés.
2. **Crear imagen** a partir del texto.
3. **Describir** la imagen en inglés con BLIP.
4. **Profundidad**: Depth Anything V2 estima un mapa de profundidad relativa.

En la pantalla se puede ejecutar cualquier combinación: solo la 1, solo la 3, de
la 1 a la 3 o todas. Las etapas 1 y 2 necesitan texto; las etapas 3 y 4 usan la
imagen creada o, si no se crea ninguna, la imagen subida.

El modo **ligero** usa OPUS-MT, Tiny-SD, BLIP Base y Depth Anything V2 Small. El
modo **complejo** usa NLLB, SDXL-Turbo, BLIP Large y Depth Anything V2 Base. El

Cada fase también puede probarse por separado:


Requiere PyTorch, Transformers, Diffusers, Accelerate, SentencePiece, Pillow y
Gradio; la primera ejecución descarga los modelos desde Hugging Face.

## Estructura

- `translator_es_en.py`, `text_to_image.py`, `clasificator.py` e
  `image_to_depth.py`: llamadas a los modelos de cada fase.
- `pipeline.py`: validación, orden de las etapas y avance en directo.
- `app.py`: pantalla principal de Gradio.
- `vistas/`: interfaces para probar cada fase por separado y `estilos.css`
  para el diseño de la pantalla principal.
- `tests/`: pruebas de la coordinación y de la vista.

## Tiempos

La pantalla muestra cada etapa cuando termina y actualiza el contador de la etapa
en curso aproximadamente cada medio segundo.
