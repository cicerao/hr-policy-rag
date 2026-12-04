-- The same design on PostgreSQL with pgvector, which is where I run this kind of
-- search in production. The sample in this repository keeps vectors in memory so
-- it runs with no database. Nothing here is executed by the tests.

create extension if not exists vector;

create table policy_passage (
    passage_id  bigint generated always as identity primary key,
    doc_id      text not null,
    section     text not null,
    audience    text not null,            -- 'all', or the one role that may read it
    body        text not null,
    embedding   vector(384) not null,     -- 384 for bge-small-en-v1.5. A multilingual model such as bge-m3 is 1024.
    unique (doc_id, section)
);

-- Cosine distance, to match how the embedding model was trained.
create index policy_passage_embedding_idx on policy_passage using hnsw (embedding vector_cosine_ops);

-- Access is in the where clause, so a passage the role may not read is never a candidate.
-- $1 is the question embedding, $2 is the list of audiences the role may read.
select doc_id, section, body, 1 - (embedding <=> $1) as cosine
from policy_passage
where audience = any($2)
order by embedding <=> $1
limit 3;
