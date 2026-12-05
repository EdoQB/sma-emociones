"""
Sistema Multi-Agente (SMA) cooperativo para estimación de emociones
a partir de características fisiológicas PPG + GSR.

Clases: 0 = desagradable (negative), 1 = neutra (neutral), 2 = agradable (positive)

Arquitectura
------------
- SubjectAgent: un agente por sujeto. Entrena su modelo localmente (privado)
  y publica solo una "firma" fisiológica (centroide) + su modelo entrenado.
- MultiAgentCooperativeNetwork: coordinador. Calcula la afinidad entre un
  sujeto/muestra nuevo y cada agente, y combina las probabilidades de los
  agentes mediante voto ponderado por afinidad (consenso distribuido).

Validación: Leave-One-Subject-Out (LOSO), comparando contra un modelo
centralizado tradicional (todos los datos juntos).

Uso:
    python sma_emociones.py --csv dataset_v4.csv
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Configuración de datos
# ---------------------------------------------------------------------------
CLASS_MAP = {"negative": 0, "neutral": 1, "positive": 2}
CLASS_NAMES = ["desagradable", "neutra", "agradable"]

# Columnas que NO son features fisiológicas (etiquetas / autoinformes)
NON_FEATURE_COLS = ["persona_id", "image_type",
                    "iaps_valencia", "iaps_arousal", "sam_valencia", "sam_arousal"]

# Features "de perfil": describen el estado basal del sujeto (quién es),
# no la reacción al estímulo. Se usan para la firma/afinidad.
PROFILE_FEATURES = ["ppg_hr_base", "ppg_hrv_rmssd", "ppg_hrv_sdnn",
                    "ppg_pa_base", "gsr_ea_base", "gsr_tonica_pendiente"]


def load_data_by_subject(csv_path: str, subject_normalize: bool = True):
    """Carga el CSV y lo estructura como diccionarios por sujeto.

    subject_normalize: z-score de cada feature DENTRO de cada sujeto, usando
    solo sus propias muestras (sin etiquetas). Es la forma más directa de
    reducir la variabilidad inter-sujeto y se aplica igual a ambos modelos,
    así la comparación es justa. Las features de perfil se guardan aparte
    SIN normalizar, porque ahí está precisamente la información de "quién es".

    Devuelve: X_by_subject, y_by_subject, P_by_subject, feature_names
    """
    df = pd.read_csv(csv_path)
    df = df[df["image_type"].isin(CLASS_MAP)].copy()      # descarta 'political'
    feature_names = [c for c in df.columns if c not in NON_FEATURE_COLS]

    X_by_subject, y_by_subject, P_by_subject = {}, {}, {}
    for sid, g in df.groupby("persona_id"):
        X = g[feature_names].to_numpy(dtype=float)
        if subject_normalize:
            mu = np.nanmean(X, axis=0)
            sd = np.nanstd(X, axis=0)
            sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
            mu[~np.isfinite(mu)] = 0.0
            X = (X - mu) / sd
        X_by_subject[sid] = X
        y_by_subject[sid] = g["image_type"].map(CLASS_MAP).to_numpy()
        P_by_subject[sid] = g[PROFILE_FEATURES].to_numpy(dtype=float)
    return X_by_subject, y_by_subject, P_by_subject, feature_names


def make_base_model(seed: int = 0, n_estimators: int = 200, n_jobs: int = 1):
    """Modelo base (igual para agentes y para el centralizado).
    keep_empty_features=True: si un sujeto no tiene PPG (p.ej. sensor caído),
    la columna se rellena con 0 en lugar de desaparecer."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        ExtraTreesClassifier(n_estimators=n_estimators, min_samples_leaf=2,
                             max_features="sqrt", random_state=seed, n_jobs=n_jobs),
    )


# ---------------------------------------------------------------------------
# 1. Agente local
# ---------------------------------------------------------------------------
@dataclass
class SubjectAgent:
    """Agente local asociado a un único sujeto.

    Sus datos crudos nunca salen del agente: al coordinador solo expone
    (a) su firma fisiológica, (b) predict_proba y (c) su fiabilidad estimada.
    """
    subject_id: int
    n_classes: int = 3
    seed: int = 0
    model: object = field(default=None, init=False)
    signature: np.ndarray = field(default=None, init=False)      # centroide de perfil
    reliability: float = field(default=1.0, init=False)          # acc. interna (CV)

    # -- entrenamiento local privado -------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, P: np.ndarray) -> "SubjectAgent":
        self.model = make_base_model(self.seed).fit(X, y)
        self.signature = self.compute_signature(P)
        self.reliability = self._estimate_reliability(X, y)
        return self

    @staticmethod
    def compute_signature(P: np.ndarray) -> np.ndarray:
        """Firma = centroide (mediana robusta) de las features de perfil."""
        return np.nanmedian(P, axis=0)

    def _estimate_reliability(self, X, y, k: int = 3) -> float:
        """Qué tan bien se 'entiende' el agente a sí mismo (CV estratificada
        interna). Un agente cuyas señales son ruido recibe menos peso."""
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.seed)
        scores = cross_val_score(make_base_model(self.seed, 50), X, y, cv=cv)
        return float(np.mean(scores))

    # -- servicios que el agente ofrece a la red -------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilidades (confianza) por clase, siempre con n_classes columnas."""
        proba = self.model.predict_proba(X)
        out = np.zeros((X.shape[0], self.n_classes))
        out[:, self.model.classes_] = proba
        return out

    def affinity(self, other_signature: np.ndarray, scale: np.ndarray,
                 metric: str = "euclidean") -> float:
        """Distancia entre la firma del agente y la de un sujeto/muestra
        (ambas estandarizadas con `scale` = desviación típica entre agentes).
        Devuelve una DISTANCIA (menor = más afín); el coordinador la
        convierte en peso con un softmax."""
        a = self.signature / scale
        b = other_signature / scale
        mask = np.isfinite(a) & np.isfinite(b)
        if not mask.any():
            return np.inf
        a, b = a[mask], b[mask]
        if metric == "euclidean":
            return float(np.linalg.norm(a - b) / np.sqrt(mask.sum()))
        if metric == "cosine":
            cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
            return float(1.0 - cos)               # 0 = idénticos, 2 = opuestos
        raise ValueError(f"Métrica desconocida: {metric}")


# ---------------------------------------------------------------------------
# 2. Coordinador / red cooperativa
# ---------------------------------------------------------------------------
class MultiAgentCooperativeNetwork:
    """Coordinador del SMA.

    Parámetros
    ----------
    metric       : 'euclidean' | 'cosine' para la afinidad.
    temperature  : temperatura del softmax de afinidad. Baja = confía en los
                   más parecidos; alta = voto casi uniforme.
    top_k        : solo votan los k agentes más afines (None = todos).
    use_reliability : multiplica el peso por la fiabilidad interna del agente.
    affinity_level  : 'subject' (firma del sujeto nuevo a partir de todas sus
                   muestras sin etiqueta) o 'sample' (afinidad por muestra).
    """

    def __init__(self, metric="euclidean", temperature=0.5, top_k=None,
                 use_reliability=True, affinity_level="subject", seed=0):
        self.metric = metric
        self.temperature = temperature
        self.top_k = top_k
        self.use_reliability = use_reliability
        self.affinity_level = affinity_level
        self.seed = seed
        self.agents: dict[int, SubjectAgent] = {}

    # -- entrenamiento: cada agente entrena solo con sus datos -----------
    def fit(self, X_by_subject, y_by_subject, P_by_subject, subject_ids=None):
        subject_ids = subject_ids if subject_ids is not None else list(X_by_subject)
        for sid in subject_ids:
            self.agents[sid] = SubjectAgent(sid, seed=self.seed).fit(
                X_by_subject[sid], y_by_subject[sid], P_by_subject[sid])
        return self

    def _active_agents(self, exclude):
        exclude = set(exclude or [])
        return [a for sid, a in self.agents.items() if sid not in exclude]

    # -- pesos por afinidad ----------------------------------------------
    def compute_weights(self, query_signature, agents):
        sigs = np.vstack([a.signature for a in agents])
        scale = np.nanstd(sigs, axis=0)
        scale[~np.isfinite(scale) | (scale < 1e-12)] = 1.0

        dist = np.array([a.affinity(query_signature, scale, self.metric) for a in agents])
        dist[~np.isfinite(dist)] = np.nanmax(dist[np.isfinite(dist)]) if np.isfinite(dist).any() else 1.0
        logits = -dist / self.temperature
        if self.top_k is not None and self.top_k < len(agents):
            cutoff = np.sort(logits)[-self.top_k]
            logits[logits < cutoff] = -np.inf
        w = np.exp(logits - logits.max())
        if self.use_reliability:
            rel = np.array([a.reliability for a in agents])
            w *= np.clip(rel - 1 / 3, 0.01, None)   # descuenta el azar (1/3)
        return w / w.sum()

    # -- consenso distribuido --------------------------------------------
    def predict_proba(self, X, P, exclude=None, return_weights=False):
        """X: features de las muestras del sujeto nuevo; P: sus features de perfil.
        exclude: ids de agentes que no deben votar (p.ej. el propio sujeto en LOSO)."""
        agents = self._active_agents(exclude)
        probas = np.stack([a.predict_proba(X) for a in agents])   # (A, n, C)

        if self.affinity_level == "subject":
            w = self.compute_weights(SubjectAgent.compute_signature(P), agents)
            fused = np.tensordot(w, probas, axes=1)               # (n, C)
            weights = w
        else:  # afinidad por muestra
            W = np.stack([self.compute_weights(P[i], agents) for i in range(len(X))])
            fused = np.einsum("na,anc->nc", W, probas)
            weights = W
        return (fused, weights) if return_weights else fused

    def predict(self, X, P, exclude=None):
        return self.predict_proba(X, P, exclude).argmax(axis=1)


# ---------------------------------------------------------------------------
# 3. Validación experimental
# ---------------------------------------------------------------------------
def loso_centralized(X_by, y_by, seed=0):
    """Baseline: un único modelo con todos los sujetos de entrenamiento juntos."""
    y_true, y_pred, per_subject = [], [], {}
    for test_sid in X_by:
        tr = [s for s in X_by if s != test_sid]
        model = make_base_model(seed, n_jobs=-1).fit(np.vstack([X_by[s] for s in tr]),
                                          np.concatenate([y_by[s] for s in tr]))
        pred = model.predict(X_by[test_sid])
        y_true.append(y_by[test_sid]); y_pred.append(pred)
        per_subject[test_sid] = accuracy_score(y_by[test_sid], pred)
    return np.concatenate(y_true), np.concatenate(y_pred), per_subject


def loso_multiagent(network, X_by, y_by, P_by):
    """LOSO para el SMA. Los agentes no dependen del sujeto de prueba, así que
    se entrenan una vez y en cada pliegue se EXCLUYE al agente del sujeto test
    (equivale exactamente a reentrenar la red sin él)."""
    y_true, y_pred, per_subject = [], [], {}
    for test_sid in X_by:
        pred = network.predict(X_by[test_sid], P_by[test_sid], exclude=[test_sid])
        y_true.append(y_by[test_sid]); y_pred.append(pred)
        per_subject[test_sid] = accuracy_score(y_by[test_sid], pred)
    return np.concatenate(y_true), np.concatenate(y_pred), per_subject


def random_split_centralized(X_by, y_by, seed=0, k=5):
    """Referencia NO válida para generalización: CV aleatoria mezclando
    sujetos. Muestras del mismo sujeto caen en train y test a la vez, por lo
    que el modelo 'reconoce a la persona' y el número sale inflado."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    X = np.vstack(list(X_by.values())); y = np.concatenate(list(y_by.values()))
    cv = StratifiedKFold(k, shuffle=True, random_state=seed)
    pred = cross_val_predict(make_base_model(seed, n_jobs=-1), X, y, cv=cv)
    return y, pred


def report(name, y_true, y_pred, per_subject):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    ps = np.array(list(per_subject.values()))
    print(f"{name:<38} Acc={acc:.3f}  F1-macro={f1:.3f}  "
          f"Acc por sujeto={ps.mean():.3f}±{ps.std():.3f}")
    return {"modelo": name, "accuracy": acc, "f1_macro": f1,
            "acc_sujeto_media": ps.mean(), "acc_sujeto_std": ps.std()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="dataset_v4.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    results = []
    for norm in (False, True):
        tag = "norm. por sujeto" if norm else "crudo"
        X_by, y_by, P_by, feats = load_data_by_subject(args.csv, subject_normalize=norm)
        if not norm:
            n = sum(len(v) for v in y_by.values())
            print(f"Sujetos: {len(X_by)} | muestras: {n} | features: {len(feats)} | azar = 0.333\n")
        print(f"--- Features {tag} ---")

        yt, yp = random_split_centralized(X_by, y_by, args.seed)
        results.append({**report(f"Centralizado CV aleatoria* [{tag}]", yt, yp, {0: accuracy_score(yt, yp)}), "datos": tag})
        yt, yp, ps = loso_centralized(X_by, y_by, args.seed)
        results.append({**report(f"Centralizado [{tag}]", yt, yp, ps), "datos": tag})

        net = MultiAgentCooperativeNetwork(seed=args.seed).fit(X_by, y_by, P_by)
        configs = {
            "SMA voto uniforme":              dict(temperature=1e6, use_reliability=False),
            "SMA afinidad euclídea":          dict(metric="euclidean", temperature=0.5, use_reliability=False),
            "SMA afinidad coseno":            dict(metric="cosine", temperature=0.2, use_reliability=False),
            "SMA afinidad + fiabilidad":      dict(metric="euclidean", temperature=0.5, use_reliability=True),
            "SMA top-10 + fiabilidad":        dict(metric="euclidean", temperature=0.5, top_k=10, use_reliability=True),
        }
        for cname, cfg in configs.items():
            for k, v in cfg.items():
                setattr(net, k, v)
            net.top_k = cfg.get("top_k", None)
            net.metric = cfg.get("metric", "euclidean")
            yt, yp, ps = loso_multiagent(net, X_by, y_by, P_by)
            results.append({**report(f"{cname} [{tag}]", yt, yp, ps), "datos": tag})
            if cname == "SMA afinidad + fiabilidad" and norm:
                cm = confusion_matrix(yt, yp)
        print()

    print("Matriz de confusión (SMA afinidad + fiabilidad, norm. por sujeto)")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES))
    pd.DataFrame(results).to_csv("resultados_loso.csv", index=False)
    print("\nResultados guardados en resultados_loso.csv")


if __name__ == "__main__":
    main()
