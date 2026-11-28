"""
Лабораторна робота 2 — статистичні ознаки часових вікон і пороговий алгоритм
розпізнавання активності (стояння / ходьба / біг).

Конвеєр: CSV -> перевірка полів -> підготовка (сортування, дублікати, розриви)
-> вікна (не перетинають межі сесій і розривів) -> ознаки -> порогові правила.
Мітка activity НІКОЛИ не використовується як ознака — лише для оцінювання.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["stand", "walk", "run"]
STATUS_OK, STATUS_UNKNOWN, STATUS_INVALID = "ok", "unknown", "invalid_input"

# Підтримувані назви колонок (формат ЛР1 та скорочений формат методички)
ALIASES = {"acc_x": "ax", "acc_y": "ay", "acc_z": "az", "gyro_x": "gx", "gyro_y": "gy", "gyro_z": "gz"}
REQUIRED = ["timestamp", "ax", "ay", "az", "gx", "gy", "gz", "session_id"]
SIGNALS = ["ax", "ay", "az", "a", "gx", "gy", "gz", "g"]
STATS = ["mean", "std", "range", "rms", "iqr"]


# ---------------------------------------------------------------------------
# 1. Завантаження та перевірка
# ---------------------------------------------------------------------------
def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in ALIASES.items() if k in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"У файлі відсутні обов'язкові поля: {missing}")
    return df


def prepare(df: pd.DataFrame, gap_factor: float = 3.0) -> tuple[pd.DataFrame, dict]:
    """Сортування, видалення технічних дублікатів, пошук розривів.

    timestamp — наносекунди від епохи Unix. Великі розриви (> gap_factor × медіанний
    період) не заповнюються: вони розділяють сесію на неперервні фрагменти (block_id).
    """
    info = {"rows_in": int(len(df))}
    if "participant_id" not in df.columns:
        df = df.assign(participant_id="unknown")
    df = df.sort_values(["participant_id", "session_id", "timestamp"]).reset_index(drop=True)
    dup = df.duplicated(subset=["participant_id", "session_id", "timestamp"])
    info["duplicates_removed"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)
    df["a"] = np.sqrt(df.ax ** 2 + df.ay ** 2 + df.az ** 2)
    df["g"] = np.sqrt(df.gx ** 2 + df.gy ** 2 + df.gz ** 2)
    blocks, gaps = [], 0
    for _, g in df.groupby(["participant_id", "session_id"], sort=False):
        dt = np.diff(g.timestamp.to_numpy()) / 1e9
        med = np.median(dt) if len(dt) else 0.02
        brk = np.concatenate([[False], dt > gap_factor * med])
        gaps += int(brk.sum())
        blocks.append(np.cumsum(brk))
    df["block_id"] = np.concatenate(blocks) if blocks else []
    info["gaps"] = gaps
    info["rows_out"] = int(len(df))
    return df, info


# ---------------------------------------------------------------------------
# 2. Вікна та ознаки
# ---------------------------------------------------------------------------
def _stats(x: np.ndarray, prefix: str) -> dict:
    q75, q25 = np.percentile(x, [75, 25])
    return {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std(ddof=0), f"{prefix}_range": x.max() - x.min(),
            f"{prefix}_rms": np.sqrt(np.mean(x ** 2)), f"{prefix}_iqr": q75 - q25}


def _periodicity(a: np.ndarray, fs: float) -> dict:
    """Частота циклу кроку за автокореляцією |a| (лаг 0,4–2 с) та її сила (висота піку)."""
    x = a - a.mean()
    den = np.dot(x, x)
    lo, hi = int(0.4 * fs), min(int(2.0 * fs), len(x) - 2)
    if den < 1e-12 or hi <= lo:
        return {"a_acf_peak": 0.0, "a_cycle_hz": 0.0}
    ac = np.correlate(x, x, "full")[len(x) - 1:] / den
    k = lo + int(np.argmax(ac[lo:hi]))
    return {"a_acf_peak": float(ac[k]), "a_cycle_hz": float(fs / k)}


def make_windows(df: pd.DataFrame, win_s: float = 3.0, step_s: float = 1.5, fs: float | None = None,
                 min_fill: float = 0.9) -> tuple[pd.DataFrame, dict]:
    """Формує вікна всередині неперервних фрагментів кожної сесії.

    Повертає таблицю ознак (один рядок = одне вікно) і лічильники відкинутих вікон.
    Мітка вікна (true_activity): одна активність у всіх рядках; якщо у вікні є перехід
    або кілька міток — 'transition'; якщо є рядки поза активною ділянкою — вікно відкидається.
    """
    rows, info = [], {"windows": 0, "tail_dropped": 0, "outside_active": 0}
    has_label = "activity" in df.columns
    has_seg = "segment" in df.columns
    for (pid, sid, blk), g in df.groupby(["participant_id", "session_id", "block_id"], sort=False):
        ts = g.timestamp.to_numpy()
        f_s = fs or 1e9 / np.median(np.diff(ts))
        n, step = int(round(win_s * f_s)), int(round(step_s * f_s))
        if len(g) < n:
            info["tail_dropped"] += 1
            continue
        starts = range(0, len(g) - n + 1, step)
        info["tail_dropped"] += int((len(g) - n) % step != 0)
        sig = {s: g[s].to_numpy() for s in SIGNALS}
        lab = g["activity"].to_numpy() if has_label else None
        seg = g["segment"].to_numpy() if has_seg else None
        for k, s in enumerate(starts):
            e = s + n
            w = {"participant_id": pid, "session_id": sid, "window_id": f"{sid}_b{blk}_w{k:03d}",
                 "t_start": (ts[s] - ts[0]) / 1e9, "t_end": (ts[e - 1] - ts[0]) / 1e9,
                 "ts_start": int(ts[s]), "ts_end": int(ts[e - 1]), "n_samples": n}
            if seg is not None and np.isin(seg[s:e], ["edge", "handling"]).any():
                info["outside_active"] += 1
                continue
            # перевірка придатності вікна
            span = (ts[e - 1] - ts[s]) / 1e9
            block = np.column_stack([sig[c][s:e] for c in SIGNALS])
            w["valid"] = bool(np.isfinite(block).all() and span <= win_s * 1.1 and n >= min_fill * win_s * f_s)
            for c in SIGNALS:
                w.update(_stats(sig[c][s:e], c))
            w.update(_periodicity(sig["a"][s:e], f_s))
            if has_label:
                labs = set(lab[s:e])
                segs = set(seg[s:e]) if seg is not None else {"active"}
                w["true_activity"] = lab[s] if (len(labs) == 1 and segs == {"active"}) else "transition"
            rows.append(w)
    feats = pd.DataFrame(rows)
    info["windows"] = int(len(feats))
    return feats, info


FEATURE_COLUMNS = [f"{s}_{st}" for s in SIGNALS for st in STATS] + ["a_acf_peak", "a_cycle_hz"]


# ---------------------------------------------------------------------------
# 3. Підбір порогів (лише на development-даних)
# ---------------------------------------------------------------------------
def fit_threshold(lo: np.ndarray, hi: np.ndarray) -> dict:
    """Поріг між класом з меншими (lo) і більшими (hi) значеннями ознаки.

    Якщо класи на development не перекриваються — поріг посередині проміжку між ними
    (у лог-шкалі, бо ознаки відрізняються на порядки). Інакше — кандидат із сітки квантилів,
    що максимізує збалансовану точність.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    gap = hi.min() - lo.max()
    if gap > 0:
        a, b = max(lo.max(), 1e-6), hi.min()
        thr = float(np.sqrt(a * b))                     # середнє геометричне
        return {"threshold": thr, "separable": True, "gap": float(gap), "balanced_acc": 1.0,
                "lo_max": float(lo.max()), "hi_min": float(hi.min())}
    cand = np.unique(np.quantile(np.concatenate([lo, hi]), np.linspace(0.01, 0.99, 197)))
    bacc = [0.5 * ((lo < c).mean() + (hi >= c).mean()) for c in cand]
    i = int(np.argmax(bacc))
    return {"threshold": float(cand[i]), "separable": False, "gap": float(gap), "balanced_acc": float(bacc[i]),
            "lo_max": float(lo.max()), "hi_min": float(hi.min())}


def fit_config(dev: pd.DataFrame, rest_feats=("a_std", "g_rms"), move_feats=("a_std", "g_mean"),
               win_s: float = 3.0, step_s: float = 1.5) -> dict:
    d = dev[dev.true_activity.isin(CLASSES) & dev.valid]
    thr = {}
    for f in rest_feats:   # стояння (менше) vs рух (більше)
        thr[f"rest:{f}"] = fit_threshold(d.loc[d.true_activity == "stand", f], d.loc[d.true_activity != "stand", f])
    for f in move_feats:   # ходьба (менше) vs біг (більше)
        thr[f"move:{f}"] = fit_threshold(d.loc[d.true_activity == "walk", f], d.loc[d.true_activity == "run", f])
    return {"window_s": win_s, "step_s": step_s, "std_ddof": 0, "acceleration": "linear (без гравітації)",
            "rest_features": list(rest_feats), "move_features": list(move_feats),
            "thresholds": {k: round(v["threshold"], 4) for k, v in thr.items()},
            "fit_details": thr, "classes": CLASSES,
            "rules": [
                "0. invalid_input: вікно містить нечислові/нескінченні значення, розрив або < 90 % вимірювань",
                "1. stand: усі ознаки спокою < своїх порогів",
                "2. unknown: ознаки спокою суперечать одна одній (одна < порогу, інша ≥)",
                "3. run: усі ознаки руху ≥ своїх порогів",
                "4. walk: усі ознаки руху < своїх порогів",
                "5. unknown: ознаки руху суперечать одна одній",
                "Рівність порогу відноситься до класу з більшою інтенсивністю (≥)."]}


# ---------------------------------------------------------------------------
# 4. Класифікація (правила застосовуються в заданому порядку)
# ---------------------------------------------------------------------------
def classify(feats: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    T = cfg["thresholds"]
    out = []
    for _, w in feats.iterrows():
        if not w.get("valid", True):
            out.append(("invalid_input", STATUS_INVALID)); continue
        rest = [w[f] >= T[f"rest:{f}"] for f in cfg["rest_features"]]      # True = ознака руху
        if not any(rest):
            out.append(("stand", STATUS_OK)); continue
        if not all(rest):
            out.append(("unknown", STATUS_UNKNOWN)); continue
        fast = [w[f] >= T[f"move:{f}"] for f in cfg["move_features"]]
        if all(fast):
            out.append(("run", STATUS_OK))
        elif not any(fast):
            out.append(("walk", STATUS_OK))
        else:
            out.append(("unknown", STATUS_UNKNOWN))
    res = feats.copy()
    res["predicted_activity"] = [p for p, _ in out]
    res["status"] = [s for _, s in out]
    return res


def save_config(cfg: dict, path: Path):
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
