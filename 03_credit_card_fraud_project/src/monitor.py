import numpy as np
import pandas as pd

from src.dataset import FEATURES, TARGET, labeled
from src.decision import decide, total_cost
from src.features import FEATURES_PATH
from src.models import risk_score
from src.tracking import FIRST_VERSION, load_model

BASELINE_START, BASELINE_END = "2016-07-01", "2016-10-01"   # modelin iyi çalıştığı bilinen dönem
END = "2019-01-01"
ALARM_RATIO = 0.5    # normal değerinin yarısının altına inerse alarm
PSI_ALARM = 0.25     # sektörde yaygın sınır: 0.1 dikkat, 0.25 alarm


def psi(reference, current):
    """İki dönemin dağılım farkı (Population Stability Index). 0: aynı."""
    if pd.api.types.is_float_dtype(reference):
        edges = np.unique(np.r_[-np.inf, reference.quantile(np.arange(0.1, 1, 0.1)), np.inf])
        reference, current = pd.cut(reference, edges), pd.cut(current, edges)
    a, b = reference.value_counts(normalize=True).align(current.value_counts(normalize=True), fill_value=0)
    a, b = a.astype(float) + 1e-4, b.astype(float) + 1e-4   # sıfıra bölme olmasın
    return float(((a - b) * np.log(a / b)).sum())


def signals(df, reference):
    """İlk ikisi etiket beklemez, isabet doğrulama cevaplarından öğrenilir, yakalama oranı itirazlarla geç gelir."""
    known = labeled(df)
    touched = known["decision"] != "approve"
    fraud = known[TARGET] == 1
    return {
        "en büyük PSI": round(max(psi(reference[name], df[name]) for name in FEATURES), 3),
        "engelleme (10 binde)": round((df["decision"] == "block").mean() * 10_000, 1),
        "müdahale isabeti": round(known.loc[touched, TARGET].mean(), 3),
        "yakalama oranı": round(touched[fraud].mean(), 3),   # sahte yoksa boş kalır, alarm vermez
    }


def alarms(current, baseline):
    return {
        "PSI": current["en büyük PSI"] > PSI_ALARM,
        "engelleme": current["engelleme (10 binde)"] < baseline["engelleme (10 binde)"] * ALARM_RATIO,
        "isabet": current["müdahale isabeti"] < baseline["müdahale isabeti"] * ALARM_RATIO,
        "yakalama": current["yakalama oranı"] < baseline["yakalama oranı"] * ALARM_RATIO,
    }


def saving(df):
    """Hepsini onaylamaya göre önlenen kayıp. Sahte işlem yoksa tanımsızdır."""
    nothing = total_cost(df[TARGET], df["amount"], ["approve"] * len(df))
    return 1 - total_cost(df[TARGET], df["amount"], df["decision"]) / nothing if nothing else np.nan


if __name__ == "__main__":
    df = pd.read_parquet(FEATURES_PATH)
    df = df[(df["timestamp"] >= BASELINE_START) & (df["timestamp"] < END)].copy()
    df["decision"] = decide(risk_score(load_model(FIRST_VERSION), df), df["amount"])
    reference = df[df["timestamp"] < BASELINE_END]
    baseline = signals(reference, reference)

    rows, first_alarm = {}, {}
    for month, part in df.groupby(df["timestamp"].dt.to_period("M").astype(str)):
        rows[month] = signals(part, reference)
        for name, fired in alarms(rows[month], baseline).items():
            if fired:
                first_alarm.setdefault(name, month)
        rows[month]["sahte"] = int(part[TARGET].sum())
        rows[month]["önlenen kayıp (%)"] = round(saving(labeled(part)) * 100, 1)   # sahte yoksa boş kalır
    print(pd.DataFrame(rows).T.to_string())
    print("\nİlk alarm:", {name: first_alarm.get(name, "hiç") for name in ("PSI", "engelleme", "isabet", "yakalama")})

    missed = df[(df[TARGET] == 1) & (df["decision"] == "approve") & (df["timestamp"] >= "2017-11-01")]
    print(f"\nKasım 2017'den sonra kaçan {len(missed)} sahte işlem nerede yapıldı:")
    print(missed["merchant_state"].replace("", "(online)").value_counts().head(3).to_string())
