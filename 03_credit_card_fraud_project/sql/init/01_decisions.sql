-- Canlı sistemin verdiği her karar bir satırdır.
CREATE TABLE decisions (
    transaction_id  bigint PRIMARY KEY,       -- aynı işlem iki kez gelse de tek satır olur
    -- İşlemin kendisi: consumer yeniden başlarsa kart geçmişi buradan kurulur
    timestamp       timestamp NOT NULL,
    card_id         bigint NOT NULL,
    merchant_id     bigint NOT NULL,
    amount          numeric(12, 2) NOT NULL,
    channel         text NOT NULL,
    merchant_state  text NOT NULL,            -- online işlemde boş metin
    mcc             integer NOT NULL,
    -- Karar
    risk            double precision NOT NULL,
    decision        text NOT NULL CHECK (decision IN ('approve', 'challenge', 'block')),
    reasons         text NOT NULL,            -- onaylanan işlemde boş metin
    model_version   integer NOT NULL,         -- kararı hangi model verdi
    latency_ms      double precision NOT NULL, -- mesajın gönderilmesinden karara kadar geçen süre
    decided_at      timestamptz NOT NULL DEFAULT now()
);
