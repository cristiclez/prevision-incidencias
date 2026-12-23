"""SARIMAX sobre el logaritmo, sin mirar el futuro, e intervalos por bootstrap de bloques."""

import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .datos import Series

VENTANA_TENDENCIA = 24
ARRANQUE = 13  # meses que el modelo gasta en diferenciar


def externas(series: Series, variante: str) -> list[np.ndarray]:
    return {
        "sin variables": [],
        "clientes": [series.clientes],
        "clientes e infraestructura": [series.clientes, series.infraestructura],
    }[variante]


VARIANTES = ("sin variables", "clientes", "clientes e infraestructura")


def _preparar(columnas: list[np.ndarray], n: int, horizonte: int):
    """Devuelve las variables conocidas y su proyección. Solo usa los n primeros meses."""
    if not columnas:
        return None, None
    x = np.log(np.column_stack(columnas))[:n]
    x = (x - x.mean(0)) / x.std(0)
    pasado = np.arange(n - VENTANA_TENDENCIA, n)
    futuro = np.arange(n, n + horizonte)
    proyeccion = [np.polyval(np.polyfit(pasado, c[pasado], 1), futuro) for c in x.T]
    return x, np.column_stack(proyeccion)


def ajustar(y: np.ndarray, columnas: list[np.ndarray], horizonte: int):
    """Ajusta con todos los meses de y. Devuelve el ajuste y las variables proyectadas."""
    x, futuro = _preparar(columnas, len(y), horizonte)
    modelo = SARIMAX(np.log(y), exog=x, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return modelo.fit(disp=False, maxiter=300), futuro


def prever(y: np.ndarray, columnas: list[np.ndarray], horizonte: int) -> np.ndarray:
    ajuste, futuro = ajustar(y, columnas, horizonte)
    return np.exp(ajuste.forecast(horizonte, exog=futuro))


def mape(real: np.ndarray, previsto: np.ndarray) -> float:
    """Error medio en porcentaje."""
    return float(100 * np.mean(np.abs(previsto / real - 1)))


def origen_movil(series: Series, cortes=range(60, 97, 6), horizonte: int = 12) -> dict[str, list]:
    """Repite la prueba desde varios meses distintos."""
    y = series.incidencias
    errores = {nombre: [] for nombre in (*VARIANTES, "repetir el último año")}
    for n in cortes:
        real = y[n : n + horizonte]
        errores["repetir el último año"].append(mape(real, y[n - 12 : n]))
        for nombre in VARIANTES:
            errores[nombre].append(mape(real, prever(y[:n], externas(series, nombre), horizonte)))
    return errores


def futuros(
    y: np.ndarray,
    columnas: list[np.ndarray],
    horizonte: int,
    azar: np.random.Generator,
    repeticiones: int = 1000,
    bloque: int = 6,
) -> np.ndarray:
    """Simula futuros con errores pasados en bloques, para conservar su dependencia."""
    ajuste, futuro = ajustar(y, columnas, horizonte)
    errores = ajuste.resid[ARRANQUE:] - ajuste.resid[ARRANQUE:].mean()
    caminos = np.empty((repeticiones, horizonte))
    for i in range(repeticiones):
        inicios = azar.integers(0, len(errores) - bloque + 1, -(-horizonte // bloque))
        choques = np.concatenate([errores[j : j + bloque] for j in inicios])[:horizonte]
        camino = ajuste.simulate(
            horizonte,
            anchor="end",
            exog=futuro,
            state_shocks=choques[:, None],
            initial_state=ajuste.predicted_state[:, -1],
        )
        caminos[i] = np.exp(np.asarray(camino).ravel())
    return caminos
