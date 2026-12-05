# Sistema Multi-Agente cooperativo para estimación de emociones (PPG + GSR)

Proyecto de la asignatura **Sistemas Multi-Agente** — Edder Quiñones, UTB.

Cada sujeto del dataset es un **agente local autónomo** que entrena su propio modelo en privado. Un **coordinador** consulta a todos los agentes y toma la decisión final por **voto ponderado según la afinidad fisiológica y la confianza** de cada agente. El problema de aplicación es clasificar la respuesta emocional (desagradable, neutra o agradable) a partir de características de PPG y GSR.

## Arquitectura

| Componente | Rol en el SMA | Qué hace |
|---|---|---|
| `SubjectAgent` | Experto local | Entrena un ExtraTrees con los datos de su sujeto; publica su firma fisiológica (perfil basal), `predict_proba()`, `affinity()` y su fiabilidad |
| `MultiAgentCooperativeNetwork` | Coordinador / mediador | Difunde la consulta, convierte la afinidad en pesos (softmax con temperatura), aplica confianza y coalición top-k, y emite el voto ponderado |

Protocolo de una consulta:

1. `REQUEST(x, firma)`: el coordinador difunde la muestra a todos los agentes.
2. Cada agente calcula `predict_proba(x)` y `affinity(firma)`.
3. `INFORM(P_a, d_a, fiabilidad_a)`: cada agente responde.
4. El coordinador calcula `w_a ∝ exp(−d_a/T)·(fiab_a − 1/3)` y decide `ŷ = argmax Σ w_a·P_a`.

## Estructura

```
sma-emociones/
├── src/
│   ├── sma_emociones.py   # clases del SMA + experimento LOSO vs centralizado
│   └── diagnostico.py     # significancia, fiabilidad intra-sujeto, tareas binarias, semillas
├── results/
│   └── resultados_loso.csv
├── data/                  # colocar aquí dataset_v4.csv (no incluido)
└── requirements.txt
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
python src/sma_emociones.py --csv data/dataset_v4.csv   # ~4 min
python src/diagnostico.py data/dataset_v4.csv
```

## Resultados (Leave-One-Subject-Out, 53 sujetos, 1.431 ensayos)

| Regla de decisión | Accuracy | F1-macro |
|---|---|---|
| Modelo centralizado (sin sociedad) | 37,2 % | 0,371 |
| Mayoría (voto uniforme) | 37,7 % | 0,375 |
| Ponderado por afinidad | 37,9 % | 0,377 |
| Coalición top-10 + confianza | **38,2 %** | **0,378** |
| Azar (3 clases) | 33,3 % | — |

Features normalizadas por sujeto. Todos los modelos superan al azar (test binomial, p < 0,01), pero la diferencia entre el SMA y el modelo centralizado (≈1 punto) cambia de signo con la semilla.

**Interpretación (teorema del jurado de Condorcet):** cada agente local acierta en promedio un 32 % sobre sus propios datos (9 ensayos por clase), es decir, al nivel del azar. Agregar votos solo mejora la decisión si cada votante supera al azar, así que el mecanismo de coordinación funciona pero no puede crear información que los agentes no tienen.

## Trabajo futuro

- **Proactividad:** el agente del sujeto nuevo pide 2 o 3 ensayos de calibración.
- **Reputación dinámica:** actualizar la confianza con los aciertos reales (pesos multiplicativos).
- **Negociación:** protocolo Contract Net completo.
- **Descentralización:** consenso peer-to-peer por gossip, sin coordinador.
