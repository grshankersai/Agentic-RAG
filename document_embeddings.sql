-- CREATE EXTENSION IF NOT EXISTS vector;
-- CREATE SCHEMA IF NOT EXISTS rag_store;

CREATE TABLE IF NOT EXISTS document_embeddings (
    uuid UUID PRIMARY KEY,
    document_id UUID NOT NULL,
    chunk_id INTEGER NOT NULL,
    text_chunk TEXT NOT NULL,
    visual_description TEXT,
    contextual_chunk TEXT NOT NULL,
    embedding_vector VECTOR(1024) NOT NULL,
    document_type VARCHAR(50),
    content_type VARCHAR(50),
    document_source TEXT,
    document_category VARCHAR(100),
    file_name TEXT,
    page_number INTEGER,
    sheet_name VARCHAR(255),
    excel_row_start INTEGER,
    excel_row_end INTEGER,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(document_id, chunk_id)
);


CREATE INDEX IF NOT EXISTS idx_doc_category
ON document_embeddings(document_category);

CREATE INDEX IF NOT EXISTS idx_doc_hnsw
ON document_embeddings
USING hnsw(embedding_vector vector_cosine_ops);