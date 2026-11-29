"""Código del navegador para medir la espera desde el botón Crear."""

INICIAR_RELOJ = """
(...entradas) => {
    const anterior = window.relojProfundia;
    if (anterior) clearInterval(anterior.intervalo);
    const inicio = performance.now();
    const actualizar = () => {
        const valor = document.getElementById("valor-espera-total");
        if (valor) valor.textContent = ((performance.now() - inicio) / 1000).toFixed(1) + " s";
    };
    window.relojProfundia = {actualizar, intervalo: setInterval(actualizar, 100)};
    actualizar();
    return entradas;
}
"""

DETENER_RELOJ = """
() => {
    const reloj = window.relojProfundia;
    if (reloj) {
        clearInterval(reloj.intervalo);
        reloj.actualizar();
        window.relojProfundia = null;
    }
    return [];
}
"""
