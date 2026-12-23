"""De la previsión al número de técnicos."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Supuestos:
    volumen: int = 400  # incidencias del primer mes
    por_tecnico: int = 40  # incidencias que resuelve un técnico al mes


def tecnicos(caminos: np.ndarray, cobertura: float, s: Supuestos = Supuestos()) -> np.ndarray:
    """Técnicos por mes para cubrir el percentil pedido. Siempre redondea hacia arriba."""
    demanda = np.percentile(caminos, cobertura, axis=0) * s.volumen / 100
    return np.ceil(demanda / s.por_tecnico).astype(int)


def evaluar(plan: np.ndarray, incidencias: np.ndarray, s: Supuestos = Supuestos()) -> dict:
    """Compara el plan con lo que ocurrió: meses cortos y capacidad sin usar."""
    capacidad = plan * s.por_tecnico
    demanda = np.round(incidencias * s.volumen / 100)
    return {
        "meses_cortos": int((demanda > capacidad).sum()),
        "sin_usar_%": float(100 * np.maximum(capacidad - demanda, 0).sum() / capacidad.sum()),
    }
