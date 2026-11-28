"""
Пороговий алгоритм розпізнавання активності: сенсорний CSV -> прогноз для кожного вікна.

Приклад:
    python classify_activity.py data/input/test_sessions.csv --config config.json --out data/predictions_test.csv

Вхідний CSV: timestamp (нс), ax, ay, az, gx, gy, gz (або acc_*/gyro_*), session_id,
необов'язково participant_id, activity (лише для оцінювання), segment.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import rules  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Порогове розпізнавання активності за даними акселерометра та гіроскопа")
    ap.add_argument("csv", help="вхідний сенсорний CSV")
    ap.add_argument("--config", default="config.json", help="файл конфігурації з порогами")
    ap.add_argument("--out", default="predictions.csv", help="куди зберегти прогнози")
    args = ap.parse_args()

    cfg = rules.load_config(Path(args.config))
    try:
        df = rules.load_csv(args.csv)
    except ValueError as e:
        print("Помилка вхідних даних:", e)
        sys.exit(2)
    df, prep = rules.prepare(df)
    feats, winfo = rules.make_windows(df, cfg["window_s"], cfg["step_s"])
    res = rules.classify(feats, cfg)

    cols = ["window_id", "participant_id", "session_id", "t_start", "t_end", "predicted_activity", "status"]
    if "true_activity" in res.columns:
        cols.append("true_activity")
    used = sorted({f for f in cfg["rest_features"] + cfg["move_features"]})
    res[cols + used].to_csv(args.out, index=False)

    print(f"Рядків: {prep['rows_in']}, дублікатів видалено: {prep['duplicates_removed']}, розривів: {prep['gaps']}")
    print(f"Вікон: {winfo['windows']} (вікно {cfg['window_s']} с, крок {cfg['step_s']} с); "
          f"відкинуто поза активною ділянкою: {winfo['outside_active']}, неповних хвостів: {winfo['tail_dropped']}")
    print("Прогнози:", res.predicted_activity.value_counts().to_dict())
    if "true_activity" in res.columns:
        ev = res[res.true_activity.isin(rules.CLASSES)]
        if len(ev):
            acc = (ev.predicted_activity == ev.true_activity).mean()
            print(f"Accuracy на {len(ev)} розмічених вікнах: {acc:.4f}")
    print("Збережено:", args.out)


if __name__ == "__main__":
    main()
