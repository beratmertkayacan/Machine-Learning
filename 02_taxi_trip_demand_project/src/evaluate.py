import matplotlib.pyplot as plt
import pandas as pd

from src.data import FEATURES, TARGET, load_features, split_by_time
from src.db import connect
from src.metrics import mae, wape
from src.train import CHOSEN_MODEL, MODELS, baseline, predict, train

N_BUSY_ZONES = 20


def score_table(predictions, data, busy_zones):
    # Yoğun bölgeler toplam talebin çoğunu oluşturur, ayrı bakılmazsa sessiz bölgelerin hatası görünmez
    busy = data["pickup_zone_id"].isin(busy_zones)
    y = data[TARGET]
    rows = []
    for name, pred in predictions.items():
        rows.append({
            "model": name,
            "WAPE (hepsi)": round(wape(y, pred), 4),
            "WAPE (yoğun 20 bölge)": round(wape(y[busy], pred[busy]), 4),
            "WAPE (diğer bölgeler)": round(wape(y[~busy], pred[~busy]), 4),
            "MAE": round(mae(y, pred), 2),
        })
    return pd.DataFrame(rows).set_index("model")


def baselines(data):
    return {
        "baseline: geçen hafta": data["trips_lag_168"],
        "baseline: 2 hafta ort.": baseline(data),
    }


def zone_names(zone_ids):
    with connect() as conn:
        rows = conn.execute("SELECT locationid, zone FROM raw.taxi_zones WHERE locationid = ANY(%s)", (list(zone_ids),)).fetchall()
    return dict(rows)


def plot_test_week(test, test_pred, busy_zones):
    # Test ayının ilk haftası, en yoğun iki bölge
    week = test[test["pickup_hour"] < "2024-03-08"]
    names = zone_names(busy_zones[:2])
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, zone in zip(axes, busy_zones[:2]):
        part = week[week["pickup_zone_id"] == zone]
        ax.plot(part["pickup_hour"], part[TARGET], color="blue", label="gerçek")
        ax.plot(part["pickup_hour"], test_pred[part.index], color="red", label="tahmin")
        ax.set_title(f"{names[zone]} (bölge {zone})")
        ax.set_ylabel("yolculuk / saat")
        ax.legend()
    fig.suptitle("Test ayı, ilk hafta: gerçek ve tahmin")
    fig.tight_layout()
    fig.savefig("reports/test_week.png", dpi=120)


if __name__ == "__main__":
    train_part, valid, test = split_by_time(load_features())
    busy_zones = train_part.groupby("pickup_zone_id")[TARGET].sum().nlargest(N_BUSY_ZONES).index.tolist()

    # 1) Doğrulama: modeller sadece eğitim verisiyle öğrenir, seçim buraya bakılarak yapılır
    predictions = baselines(valid)
    for name, build in MODELS.items():
        model = build().fit(train_part[FEATURES], train_part[TARGET])
        predictions[name] = pd.Series(predict(model, valid, blend=False), index=valid.index)
        predictions[name + " + karışım"] = pd.Series(predict(model, valid), index=valid.index)
    print("DOĞRULAMA (Şubat), WAPE düşük = iyi")
    print(score_table(predictions, valid, busy_zones).to_string())

    # 2) Test: seçilen model doğrulama verisi de eklenerek yeniden eğitilir ve test'e tek kez bakılır
    model = train(CHOSEN_MODEL)["mean"]
    test_predictions = baselines(test)
    test_predictions[CHOSEN_MODEL] = pd.Series(predict(model, test, blend=False), index=test.index)
    test_predictions[CHOSEN_MODEL + " + karışım"] = pd.Series(predict(model, test), index=test.index)
    print(f"\nTEST (Mart), seçilen model: {CHOSEN_MODEL} + karışım")
    print(score_table(test_predictions, test, busy_zones).to_string())
    plot_test_week(test, test_predictions[CHOSEN_MODEL + " + karışım"], busy_zones)
