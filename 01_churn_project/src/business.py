# VARSAYIM: Gerçek şirkette bu üç sayı şu kaynaklardan gelir:
CONTACT_COST = 50       # çağrı merkezi ve indirim maliyeti (finans / operasyon)
ACCEPT_RATE = 0.3       # aranan churner'ın ikna olma ihtimali (geçmiş kampanya sonucu ya da A/B testi)
RETENTION_MONTHS = 12   # kurtarılan müşterinin ortalama kaç ay daha kalacağı (CLV / survival analizi)


def customer_value(X):
    # Müşterinin değeri veriden gelir: kendi aylık ücreti x kalacağı ay sayısı
    return X["MonthlyCharges"].to_numpy() * RETENTION_MONTHS


def profit(y_true, called, value, accept=ACCEPT_RATE, cost=CONTACT_COST):
    saved = (accept * value[called & (y_true == 1)]).sum()   # aranan ve gerçekten gidecek olanlardan kurtulanlar
    return saved - called.sum() * cost


def expected_value_rule(proba, value, accept=ACCEPT_RATE, cost=CONTACT_COST):
    # Müşteriyi ara, eğer beklenen kazanç arama maliyetinden büyükse. Tek bir eşik yok, her müşteriye ayrı karar.
    return proba * accept * value > cost
