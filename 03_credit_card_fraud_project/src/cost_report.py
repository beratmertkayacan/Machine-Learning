from dataclasses import replace

import numpy as np
import pandas as pd

from src.dataset import FEATURES, TARGET, load_splits
from src.decision import Costs, decide, total_cost
from src.tracking import FIRST_VERSION, load_model


def strategies(df, risk):
    """Karşılaştırılan karar yöntemleri. Eşikler karar verirken yalnızca riske bakar, tutara bakmaz."""
    online_new = (df["channel"] == "online") & (df["new_merchant"] == 1)
    return {
        "hepsini onayla": np.full(len(df), "approve"),
        "kural: online + yeni işyeri -> doğrula": np.where(online_new, "challenge", "approve"),
        "sabit eşik: risk > 0.5 -> engelle": np.where(risk > 0.5, "block", "approve"),
        # Bu iki eşik doğrulama verisinde denenip en ucuzu seçildi, yani sabit eşiğin en avantajlı hali
        "sabit iki eşik: 0.03 doğrula, 0.6 engelle": np.where(risk > 0.6, "block", np.where(risk > 0.03, "challenge", "approve")),
        "maliyete göre karar": decide(risk, df["amount"]),
    }


def summarize(df, decisions):
    fraud = df[TARGET] == 1
    stopped = fraud & (decisions != "approve")
    return {
        "doğrula": int((decisions == "challenge").sum()),
        "engelle": int((decisions == "block").sum()),
        "müdahale edilen sahte": f"{stopped.sum()}/{fraud.sum()}",
        "rahatsız edilen gerçek müşteri": int((~fraud & (decisions != "approve")).sum()),
        "maliyet ($)": round(total_cost(df[TARGET], df["amount"], decisions)),
    }


def sensitivity(df, risk):
    """Maliyet varsayımları yanlışsa ne olur? Her satırda tek bir varsayım değiştirilir."""
    base = Costs()
    scenarios = {
        "temel varsayımlar": base,
        "yanlış engelleme 10 $": replace(base, false_block=10),
        "yanlış engelleme 100 $": replace(base, false_block=100),
        "doğrulamayı %30 tamamlayamıyor": replace(base, challenge_fail_rate=0.3),
        "doğrulama sahtelerin %70'ini durduruyor": replace(base, challenge_stop_rate=0.7),
    }
    rows = {}
    for name, costs in scenarios.items():
        nothing = total_cost(df[TARGET], df["amount"], np.full(len(df), "approve"), costs)
        # Sistem temel varsayımlarla karar verir, gerçek maliyet ise senaryodaki gibi çıkar
        fixed = total_cost(df[TARGET], df["amount"], decide(risk, df["amount"], base), costs)
        known = total_cost(df[TARGET], df["amount"], decide(risk, df["amount"], costs), costs)
        rows[name] = {"önlenen kayıp (%)": round((1 - fixed / nothing) * 100, 1),
                      "maliyet doğru bilinseydi (%)": round((1 - known / nothing) * 100, 1)}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    _, valid, _ = load_splits()   # test en sona kadar kullanılmaz
    risk = load_model(FIRST_VERSION).predict_proba(valid[FEATURES])[:, 1]

    table = pd.DataFrame({name: summarize(valid, d) for name, d in strategies(valid, risk).items()}).T
    print(f"DOĞRULAMA (Temmuz-Eylül 2016): {len(valid)} etiketli işlem\n")
    print(table.to_string())
    print("\nVarsayımlar değişirse, hepsini onaylamaya göre önlenen kayıp:\n")
    print(sensitivity(valid, risk).to_string())
