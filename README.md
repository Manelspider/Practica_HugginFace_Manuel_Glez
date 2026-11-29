# Profundia

Profundia es un prototipo para ayudar a un ayuntamiento a explorar ideas
visuales: por ejemplo, un cartel de fiestas o una propuesta para una plaza.
Combina cuatro tareas de IA y permite ejecutarlas juntas o por separado.

1. **Traducción:** transforma una idea del español al inglés.
2. **Imagen:** genera un boceto a partir del texto.
3. **Descripción:** describe la imagen en inglés.
4. **Profundidad:** estima un mapa de profundidad relativa de la imagen.

El mapa es una imagen 2D: **no es una malla 3D ni una medida fiable en metros**.
Los resultados son orientativos y requieren revisión humana.

## Instalación y ejecución

Se necesita Python, conexión a internet para descargar los modelos la primera
vez y suficiente espacio en disco y memoria. En un entorno virtual, instala
PyTorch y torchvision siguiendo las [instrucciones oficiales](https://pytorch.org/get-started/locally/)
para tu sistema y, después, las demás dependencias:

```powershell
python -m pip install gradio transformers diffusers accelerate sentencepiece pillow safetensors
python app.py
```

Abre en el navegador la dirección local que muestra Gradio. La descarga inicial
puede tardar y ocupar varios gigabytes. El proyecto se ha probado en Windows con
Python 3.14.6, Gradio 6.32.0 y una GPU NVIDIA; otras combinaciones no están
certificadas. La ejecución en CPU puede ser mucho más lenta.

Para abrir una fase independiente, ejecuta `python -m controladores.traduccion`,
`python -m controladores.generacion`, `python -m controladores.descripcion` o
`python -m controladores.profundidad` desde la raíz del proyecto.
En cada vista puedes ejecutar el modelo ligero, el alternativo o comparar ambos
con la misma entrada. La comparación los ejecuta en orden y muestra sus
resultados y tiempos por separado. En generación puedes ajustar los pasos de
cada modelo; las imágenes son aleatorias y pueden variar entre ejecuciones.

## Cómo usar la pantalla principal

Selecciona las etapas, el modo y pulsa **Crear**. Las etapas 1 y 2 necesitan
texto; para 3 o 4, si no se genera una imagen, hay que subir una. Si se omite la
traducción, el texto se envía al generador tal cual: conviene escribirlo en inglés.
Los resultados de etapas no seleccionadas se ocultan.

Si se sube una referencia al generar, BLIP describe esa imagen y su descripción
se añade al texto. La imagen original no se usa directamente como entrada del
generador, por lo que no se garantiza que el resultado conserve sus detalles.
Si se selecciona también la etapa 3, esta describe después la imagen generada.

| Tarea | Modo ligero | Modo complejo |
|---|---|---|
| Traducción | OPUS-MT ES-EN | NLLB-200 distilled 600M |
| Generación | Tiny-SD | SDXL-Turbo |
| Descripción | BLIP Base | BLIP Large |
| Profundidad | Depth Anything V2 Small | Depth Anything V2 Base |

El modo ligero utiliza alternativas de menor tamaño, pero no garantiza el menor
tiempo en todos los equipos. El modo complejo tampoco garantiza mejores
resultados. La justificación y la comparación real de los traductores están en
[MEMORIA.md](MEMORIA.md).

## Organización y funcionamiento

- `app.py`: punto de entrada que arranca la aplicación principal.
- `modelos/`: cargan y ejecutan los modelos de cada tarea. Por ejemplo,
  `image_to_depth.py` contiene la inferencia de profundidad; el nombre histórico
  `clasificator.py` corresponde a descripción, no clasificación.
- `controladores/`: validan y preparan las llamadas a los modelos. `pipeline.py`
  coordina las etapas de la pantalla principal y `comparacion.py` las pruebas
  de modelos individuales.
- `vistas/`: interfaz principal, pantallas independientes y estilos.
- `tests/`: pruebas de los controladores, la conexión entre etapas y las comparativas.

Para ejecutar las pruebas sin cargar modelos: `python -m unittest discover -s tests`.

Por ejemplo, en el flujo completo, la traducción alimenta al generador y la
imagen generada alimenta a BLIP y a Depth Anything. La descripción de la etapa 3
no es una entrada de la etapa 4. Cada fase carga su modelo cuando se necesita;
se conserva el último de cada fase para reutilizarlo. Las fases de imagen,
descripción y profundidad usan un bloqueo para proteger su modelo compartido.

Se usa CUDA si PyTorch la detecta; en caso contrario, CPU. Esto no implica
ejecución conjunta CPU/GPU ni aceleración automática de una GPU AMD o APU.
El **tiempo total de espera** se mide en el navegador desde que se pulsa Crear
hasta que termina la ejecución; incluye la cola y la carga de modelos, sean
una, dos o todas las etapas. El tiempo de procesamiento en el servidor empieza
cuando se atiende la petición, por lo que no incluye la cola. El tiempo final de
cada fase excluye la carga y refleja la inferencia y su preparación local.
Los resultados aparecen al terminar cada fase; el progreso del servidor se
actualiza aproximadamente cada medio segundo.

## Límites de uso

Los modelos pueden equivocarse, generar imágenes inexactas o sesgadas y no
sustituyen una revisión profesional. Antes de usar el proyecto fuera del ámbito
educativo hay que revisar las licencias y fichas de todos los modelos: NLLB
indica uso de investigación y licencia no comercial; SDXL-Turbo tiene condiciones
de licencia propias. Consulta las fichas enlazadas en la memoria.
