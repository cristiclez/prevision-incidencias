# Previsión de incidencias

**[Pruébalo en mi web](https://cristinagonzalez.vercel.app/proyectos/incidencias)**

**¿Cuántos técnicos hacen falta para atender las incidencias de los próximos dos años?**

Caso práctico en Python para una empresa de servicios que crece. Prevé la demanda, mide cuánto se equivoca y la convierte en una decisión de plantilla. **Todos los datos son simulados.**

![Previsión, banda del 80 % y capacidad contratada](figuras/plantilla.png)

## Resultado

Error medio de cada método:

| Método | Una prueba (24 meses) | Siete pruebas (12 meses) |
|---|---|---|
| SARIMAX sin variables | 9,1 % | **6,9 %** |
| SARIMAX con clientes | 6,6 % | 7,4 % |
| SARIMAX con clientes e infraestructura | **6,5 %** | 7,6 % |
| Repetir el último año | 7,3 % | 9,6 % |

La infraestructura es una pista falsa: crece, pero no influye en los datos. Con una sola prueba gana el modelo que la incluye. Al repetirla siete veces, gana el más simple.

## Cómo funciona

| Archivo | Qué hace |
|---|---|
| [`incidencias/datos.py`](incidencias/datos.py) | Crea las series desde cero, con semilla fija |
| [`incidencias/modelo.py`](incidencias/modelo.py) | Ajusta el SARIMAX, repite la prueba en siete cortes y simula 1.000 futuros |
| [`incidencias/plantilla.py`](incidencias/plantilla.py) | Convierte la previsión en técnicos según el riesgo aceptado |
| [`tests/`](tests/) | Comprueba, entre otras cosas, que la previsión no usa datos futuros |

## Ejecutar

```bash
pip install -r requirements.txt
python -m incidencias
python -m pytest
```

## Límites

- Cada incidencia cuesta el mismo trabajo y las pendientes no pasan al mes siguiente.
- Las diferencias entre modelos son pequeñas: no demuestran cuál es mejor.
- Los resultados dependen de cómo se han simulado los datos. No describen a ninguna empresa.

Hice este proyecto a partir de lo que aprendí previendo incidencias en mis prácticas en ASAC. No contiene datos ni código de la empresa. El código de esta versión está desarrollado con ayuda de IA.
