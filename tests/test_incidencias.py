import numpy as np
import pytest
from incidencias.datos import simular
from incidencias.modelo import VARIANTES, externas, futuros, mape, prever
from incidencias.plantilla import Supuestos, evaluar, tecnicos


@pytest.fixture
def azar():
    return np.random.default_rng(2026)


@pytest.fixture
def series(azar):
    return simular(azar)


def test_misma_semilla_mismos_datos(series):
    otra = simular(np.random.default_rng(2026))
    np.testing.assert_array_equal(series.incidencias, otra.incidencias)
    assert series.incidencias[0] == pytest.approx(100)


@pytest.mark.parametrize("variante", VARIANTES)
def test_la_prevision_no_mira_el_futuro(series, variante):
    n = 84
    columnas = externas(series, variante)
    alteradas = [np.r_[c[:n], c[n:] * 5] for c in columnas]
    y = series.incidencias[:n]
    np.testing.assert_allclose(prever(y, columnas, 12), prever(y, alteradas, 12))


def test_mape():
    assert mape(np.array([100, 200]), np.array([110, 180])) == pytest.approx(10)


def test_futuros_repetibles_y_centrados(series):
    y, columnas = series.incidencias[:84], externas(series, "clientes")
    a = futuros(y, columnas, 12, np.random.default_rng(1), repeticiones=200)
    b = futuros(y, columnas, 12, np.random.default_rng(1), repeticiones=200)
    np.testing.assert_array_equal(a, b)
    assert mape(prever(y, columnas, 12), np.median(a, axis=0)) < 5


def test_tecnicos_a_mano():
    # Índice 160: 160 % de 400 = 640 incidencias; a 40 por técnico, 16 técnicos.
    assert tecnicos(np.full((10, 1), 160.0), 80)[0] == 16
    assert tecnicos(np.full((10, 1), 160.1), 80)[0] == 17


def test_mas_cobertura_nunca_pide_menos_tecnicos():
    caminos = np.random.default_rng(0).normal(150, 20, (500, 24))
    planes = [tecnicos(caminos, q) for q in (50, 80, 95)]
    assert (planes[0] <= planes[1]).all() and (planes[1] <= planes[2]).all()


def test_evaluar():
    r = evaluar(np.array([2, 2]), np.array([10.0, 30.0]), Supuestos(volumen=400, por_tecnico=40))
    assert r["meses_cortos"] == 1
    assert r["sin_usar_%"] == pytest.approx(25)
