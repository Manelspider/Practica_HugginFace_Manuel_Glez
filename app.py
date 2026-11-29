"""Punto de entrada de la aplicación Profundia."""

from pathlib import Path

from vistas.principal import TEMA, demo

if __name__ == "__main__":
    demo.launch(theme=TEMA, css_paths=Path(__file__).parent / "vistas" / "estilos.css")
