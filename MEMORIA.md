# Profundia: memoria de la práctica

## Contexto y utilidad

Un ayuntamiento puede usar este prototipo para explorar bocetos de carteles o
espacios públicos antes de encargar un diseño. El personal escribe una idea,
obtiene una imagen, una descripción y un mapa de profundidad relativa. Son
orientaciones visuales, no proyectos técnicos ni imágenes oficiales.

## Tareas y elección de modelos

1. **Traducción español-inglés.** [OPUS-MT ES-EN](https://huggingface.co/Helsinki-NLP/opus-mt-es-en)
   está especializado en este par de idiomas, adecuado para traducir ideas
   municipales sin cargar un sistema multilingüe mayor.
   [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M)
   es una alternativa multilingüe destilada; en este proyecto se configura
   explícitamente para español e inglés. Su ficha indica uso de investigación,
   licencia CC-BY-NC y que no está destinado a traducciones certificadas.
2. **Texto a imagen.** [Tiny-SD](https://huggingface.co/segmind/tiny-sd)
   es un generador de difusión destilado pensado para ser más ligero.
   [SDXL-Turbo](https://huggingface.co/stabilityai/sdxl-turbo) permite generar
   con pocos pasos; se usan 512 × 512 píxeles y guía 0, según sus indicaciones.
   Los pasos se ajustan en la interfaz. Deben revisarse sus condiciones de uso.
3. **Descripción de imagen.** [BLIP Base](https://huggingface.co/Salesforce/blip-image-captioning-base)
   y [BLIP Large](https://huggingface.co/Salesforce/blip-image-captioning-large)
   generan descripciones en inglés. Base es la opción más pequeña; Large es una
   alternativa de mayor tamaño, sin que eso garantice una descripción mejor.
   La descripción ayuda a interpretar el boceto o a extraer contexto de una
   imagen de referencia.
4. **Estimación de profundidad.** [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
   y [Base](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf)
   ofrecen dos tamaños para estimar la profundidad relativa desde una imagen.
   Ayudan a explorar la disposición visual, pero no reconstruyen geometría 3D ni
   producen distancias métricas fiables.

La traducción alimenta al generador; la imagen generada alimenta a los modelos
de descripción y profundidad. También pueden ejecutarse etapas independientes.
Una referencia subida se describe con BLIP y esa descripción se añade al
texto para el generador: no se trata de una transformación imagen a imagen.

## Comparativa real de traductores

Se compararon los dos modelos de traducción español-inglés con cuatro entradas
idénticas, una llamada por entrada y por modelo. Equipo: Windows 11, NVIDIA
GeForce RTX 5080, Python 3.14.6, PyTorch 2.15.0+cu132 y Transformers 5.24.1.
Se realizó una traducción de calentamiento por modelo antes de medir. Los tiempos
incluyen tokenización, generación y decodificación, con sincronización CUDA, pero
excluyen la carga inicial. Son mediciones locales puntuales, no promedios de
varias ejecuciones; pueden cambiar según el equipo y la carga. La valoración es
cualitativa y orientativa, sin referencia profesional; debe revisarla una persona.

| Entrada en español | Modelo | Resultado real en inglés | Tiempo | Valoración y comentario crítico |
|---|---|---|---|---|
| Un cartel de las fiestas de Monzalbarba con una torre y fuegos artificiales. | OPUS-MT | A Monzalbarba party sign with a tower and fireworks. | 0.199 s | Aceptable: mantiene los elementos, pero «party sign» no refleja tan bien un cartel de fiestas. |
| Una plaza accesible con árboles, bancos y una fuente. | OPUS-MT | An accessible square with trees, banks and a fountain. | 0.162 s | Mejorable: «banks» es ambiguo y puede interpretarse como entidades bancarias, no bancos para sentarse. |
| El ayuntamiento cerrará el parque mañana por obras. | OPUS-MT | The town hall will close the park tomorrow for construction. | 0.266 s | Aceptable: conserva cierre, fecha y motivo; «town hall» puede referirse al edificio. |
| No hay aparcamiento cerca del centro de salud. | OPUS-MT | There is no parking near the health center. | 0.214 s | Buena: conserva el significado y la negación. |
| Un cartel de las fiestas de Monzalbarba con una torre y fuegos artificiales. | NLLB | A sign from the Monzalbarba parties with a tower and fireworks. | 0.353 s | Aceptable: mantiene los elementos, pero «sign from the parties» resulta poco natural. |
| Una plaza accesible con árboles, bancos y una fuente. | NLLB | An accessible square with trees, benches and a fountain. | 0.253 s | Buena: «benches» resuelve la ambigüedad de los bancos. |
| El ayuntamiento cerrará el parque mañana por obras. | NLLB | The city council will close the park tomorrow for construction. | 0.254 s | Buena: conserva el mensaje y usa «city council» para la institución. |
| No hay aparcamiento cerca del centro de salud. | NLLB | There's no parking near the health center. | 0.314 s | Buena: conserva el significado y la negación, con una contracción. |

En estas cuatro llamadas, la media observada fue 0.210 s para OPUS-MT y
0.294 s para NLLB. OPUS-MT fue más rápido en tres de las cuatro entradas; NLLB
resolvió mejor la ambigüedad de «bancos» en este ejemplo. La muestra es pequeña:
no demuestra que uno sea siempre más rápido o exacto. Los errores pueden
propagarse a la imagen generada, por lo que conviene revisar la traducción.

## Comprobación frente a la actividad

- **Cuatro tareas y justificación:** traducción, generación, descripción y
  profundidad, con alternativas y motivos técnicos expuestos arriba.
- **Integración:** traducción → generación y generación → descripción/profundidad.
- **Gradio:** selección de etapas y modelos, pasos ajustables, interfaz propia y
  progreso por etapa. Se puede cargar una imagen cuando no se genera otra.
- **Comparación:** cuatro llamadas reales por cada uno de dos traductores, con
  entradas, salidas, tiempos y valoración crítica en la tabla.
- **Dominio:** exploración de bocetos para comunicación y espacios municipales.

Antes de entregar, revisa la memoria y las licencias, exporta la versión final a
PDF si realizas cambios y comprueba que el repositorio publicado contiene los
archivos necesarios. La calificación final corresponde al profesorado.
