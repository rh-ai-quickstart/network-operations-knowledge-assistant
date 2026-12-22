# Open Telco AI in NOKA

## Is NOKA using OTel 2.0?

No. NOKA's default configuration does not use an Open Telco AI OTel 2.0 model. NOKA's default retrieval model is `farbodtavakkoli/OTel-Embedding-109M`, an Open Telco AI embedding model. `farbodtavakkoli/OTel-2.0-LLM-31B-IT` belongs to the separately published OTel 2.0 language-model series. NOKA's default answer-generation model is a fine-tuned gpt-oss-20b. Check the deployment's embedding and serving configuration to verify its active model IDs.

## What is Open Telco AI?

Open Telco AI (OTel) publishes telecom-focused datasets, benchmarks, models, and recipes. Its model families cover several stages of a telecom assistant. An embedding model turns text into vectors for similarity search. A reranker can reorder the retrieved passages by relevance. A language model generates an answer from the query and the selected passages.

## How does NOKA use OTel-Embedding-109M?

During indexing, NOKA converts chunks of runbooks and operator documents into 768-dimensional vectors. At query time the same embedding model encodes the question so the vector store can retrieve similar passages. The default 109-million-parameter model runs inline on CPU. The answer-generation model can use the retrieved passages as evidence.

## Sources

- [Open Telco AI project](https://github.com/farbodtavakkoli/OTel)
- [OTel-Embedding-109M model card](https://huggingface.co/farbodtavakkoli/OTel-Embedding-109M)
- [OTel 2.0 language model card](https://huggingface.co/farbodtavakkoli/OTel-2.0-LLM-31B-IT)
