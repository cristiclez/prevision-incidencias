"""python -m incidencias: ejecuta el caso completo y guarda la figura."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .datos import simular
from .modelo import VARIANTES, externas, futuros, mape, origen_movil, prever
from .plantilla import Supuestos, evaluar, tecnicos

SEMILLA, PRUEBA = 2026, 24


def dibujar(real, caminos, plan, destino: Path) -> None:
    s = Supuestos()
    corte = len(real) - PRUEBA
    meses = np.arange(1, len(real) + 1)
    bajo, medio, alto = np.percentile(caminos, [10, 50, 90], axis=0) * s.volumen / 100
    fig, eje = plt.subplots(figsize=(10, 4.6), layout="constrained")
    eje.fill_between(
        meses[corte:], bajo, alto, color="#2436e0", alpha=0.18, lw=0, label="Banda del 80 %"
    )
    eje.plot(meses[corte:], medio, color="#2436e0", lw=2, label="Previsión mediana")
    eje.plot(meses, real * s.volumen / 100, color="#1b1f24", lw=1.6, label="Incidencias simuladas")
    eje.step(
        meses[corte:],
        plan * s.por_tecnico,
        where="mid",
        color="#c2570c",
        lw=2,
        label="Capacidad contratada (percentil 80)",
    )
    eje.axvline(corte + 0.5, color="#8a929c", ls=":")
    eje.set(xlabel="Mes", ylabel="Incidencias al mes", ylim=(0, None))
    eje.spines[["top", "right"]].set_visible(False)
    eje.legend(frameon=False, loc="lower right", ncols=2)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=130)
    plt.close(fig)


def main() -> None:
    opciones = argparse.ArgumentParser(description=__doc__)
    opciones.add_argument("--figura", type=Path, default=Path("figuras/plantilla.png"))
    destino = opciones.parse_args().figura

    azar = np.random.default_rng(SEMILLA)
    series = simular(azar)
    y = series.incidencias
    pasado, real = y[:-PRUEBA], y[-PRUEBA:]

    print("Error medio (%)            una prueba   siete pruebas")
    movil = origen_movil(series)
    for nombre in VARIANTES:
        una = mape(real, prever(pasado, externas(series, nombre), PRUEBA))
        print(f"{nombre:<27}{una:10.1f}{np.mean(movil[nombre]):16.1f}")
    ingenua = np.tile(pasado[-12:], PRUEBA // 12)
    nombre = "repetir el último año"
    print(f"{nombre:<27}{mape(real, ingenua):10.1f}{np.mean(movil[nombre]):16.1f}")

    caminos = futuros(pasado, externas(series, "clientes"), PRUEBA, azar)
    bajo, alto = np.percentile(caminos, [10, 90], axis=0)
    print(
        f"\nLa banda del 80 % contiene {((real >= bajo) & (real <= alto)).sum()} de {PRUEBA} meses\n"
    )
    print("Percentil  técnicos  meses cortos  capacidad sin usar")
    for q in (50, 60, 70, 80, 90, 95):
        plan = tecnicos(caminos, q)
        r = evaluar(plan, real)
        print(
            f"{q:9}{f'{plan.min()}-{plan.max()}':>10}{r['meses_cortos']:14}{r['sin_usar_%']:18.1f} %"
        )
    dibujar(y, caminos, tecnicos(caminos, 80), destino)
    print(f"\nFigura guardada en {destino}")


if __name__ == "__main__":
    main()
