"""Series mensuales inventadas desde cero, en índices (mes 1 = 100).

Los parámetros están elegidos a mano. No usan ni imitan datos de ninguna empresa.
"""

from dataclasses import dataclass

import numpy as np

MESES = 108


@dataclass(frozen=True)
class Series:
    incidencias: np.ndarray
    clientes: np.ndarray
    infraestructura: np.ndarray


def simular(azar: np.random.Generator, meses: int = MESES) -> Series:
    """La infraestructura crece, pero no influye: es una pista falsa para el modelo."""
    t = np.arange(meses)

    def crecer(media: float, volatilidad: float) -> np.ndarray:
        pasos = np.r_[0, azar.normal(media, volatilidad, meses - 1)]
        return 100 * np.exp(np.cumsum(pasos))

    clientes = crecer(0.006, 0.008)
    infraestructura = crecer(0.010, 0.020)
    ruido = np.zeros(meses)
    for i in range(1, meses):
        ruido[i] = 0.6 * ruido[i - 1] + azar.normal(0, 0.05)
    estacional = 0.10 * np.sin(2 * np.pi * t / 12) + 0.05 * np.cos(4 * np.pi * t / 12)
    y = 100 * (clientes / 100) ** 0.8 * np.exp(estacional + ruido)
    return Series(100 * y / y[0], clientes, infraestructura)
