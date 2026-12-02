# Retrieval-Augmented Generation Basics

## The pipeline

Retrieval-augmented generation (RAG) answers a question in two steps. First, a retriever finds the passages from a knowledge base that are most relevant to the question. Second, a language model generates an answer using those passages as context. Grounding the model in retrieved text reduces hallucination and lets the system answer questions about private or recent documents without retraining the model.

## Chunking

Documents are split into chunks before indexing. Chunks that are too large dilute the embedding with unrelated content and waste the context window. Chunks that are too small lose surrounding context, so a single chunk may not contain enough information to answer the question. An overlap between neighbouring chunks keeps a sentence that crosses a boundary retrievable from at least one chunk.

## Embeddings and vector search

An embedding model maps text to a dense vector, and semantically similar texts end up close together. Cosine similarity, inner product and Euclidean distance are the common similarity measures. The same embedding model must be used at indexing time and at query time.

Exact nearest-neighbour search compares the query with every vector, which is slow for large collections. Approximate nearest neighbour (ANN) indexes trade a little recall for speed. In pgvector, HNSW builds a multi-layer graph and usually gives a better speed-recall trade-off, while IVFFlat clusters vectors into lists and needs training data before the index is built.

## Hybrid search and reranking

Dense retrieval is good at paraphrases but can miss exact keywords such as error codes, product names or identifiers. BM25 is a sparse keyword ranking function that scores documents by term frequency and inverse document frequency, with length normalisation. Hybrid search combines both.

Reciprocal Rank Fusion (RRF) merges ranked lists without needing comparable scores: each document receives the sum of 1 / (k + rank) over the lists, with k commonly set to 60.

A reranker is a cross-encoder that reads the query and a candidate passage together and outputs a relevance score. It is more accurate than a bi-encoder but too slow to run over the whole corpus, so it is applied only to the top candidates returned by the first-stage retriever.

## Evaluating RAG

Retrieval and generation should be evaluated separately. Retrieval metrics include hit rate, recall@k and mean reciprocal rank (MRR). Generation metrics include faithfulness, which checks whether every claim in the answer is supported by the retrieved context, and answer correctness against a reference answer. A system should also be tested on questions that the knowledge base cannot answer, to check that it admits it does not know.
