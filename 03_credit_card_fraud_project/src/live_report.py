"""Canlı kararların karnesi. Etiketler sonradan gelir, gerçekte müşteri itirazlarıyla."""
import pandas as pd

from src.dataset import TARGET, labeled
from src.db import connect
from src.features import FEATURES_PATH
from src.history import LIVE_START
from src.models import risk_score
from src.monitor import saving
from src.tracking import champion_version, load_model


def read_decisions(conn):
    cursor = conn.execute("SELECT transaction_id, risk AS live_risk, decision, latency_ms, model_version FROM decisions")
    return pd.DataFrame(cursor.fetchall(), columns=[column.name for column in cursor.description])


if __name__ == "__main__":
    with connect() as conn:
        decisions = read_decisions(conn)
    if decisions.empty:
        raise SystemExit("Henüz karar yok. Önce consumer ve producer çalıştırılmalı.")
    features = pd.read_parquet(FEATURES_PATH, filters=[("timestamp", ">=", LIVE_START)])
    df = features.merge(decisions, on="transaction_id")

    print(f"{len(df)} karar:", df["decision"].value_counts().to_dict())
    # Yalnızca son gün: önceki günlerde consumer kapalıyken biriken mesajların bekleme süresi de vardır
    last_day = df[df["timestamp"] >= df["timestamp"].max().normalize()]
    print("\ngecikme, son gün (ms):", last_day["latency_ms"].quantile([0.5, 0.95, 0.99]).round().astype(int).to_dict())

    same_model = df[df["model_version"] == champion_version()]
    if len(same_model):
        gap = (risk_score(load_model(), same_model) - same_model["live_risk"]).abs()
        print(f"canlı ve toplu hesap arasındaki en büyük risk farkı: {gap.max():.1e} ({(gap > 1e-9).sum()} işlem farklı)")

    known = labeled(df)
    fraud, genuine = known[known[TARGET] == 1], known[known[TARGET] == 0]
    if len(fraud):
        touched = fraud["decision"] != "approve"
        print(f"\nyakalanan sahte: {touched.sum()}/{len(fraud)}, önlenen kayıp: %{saving(known) * 100:.1f}")
        print("rahatsız edilen gerçek müşteri:", (genuine["decision"] != "approve").sum(), "/", len(genuine))
        print("\nkanala göre:")
        print(touched.groupby(fraud["channel"]).agg(yakalanan="sum", sahte="size").to_string())
