-- Okunamayan mesajlar kaybolmaz, sebebiyle birlikte buraya ayrılır ve sonradan incelenir.
CREATE TABLE IF NOT EXISTS rejected_messages (
    partition_id    integer NOT NULL,
    message_offset  bigint NOT NULL,          -- mesajın Kafka'daki yeri
    value           text NOT NULL,
    error           text NOT NULL,
    rejected_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (partition_id, message_offset)
);
