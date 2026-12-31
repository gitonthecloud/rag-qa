CREATE TABLE IF NOT EXISTS chunks (
    id        bigserial PRIMARY KEY,
    source    text NOT NULL,
    content   text NOT NULL,
    embedding vector(384) NOT NULL
);
