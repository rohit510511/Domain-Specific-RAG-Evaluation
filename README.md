# Domain-Specific RAG Evaluation Framework

A comparative evaluation framework for **Base LLM**, **Traditional Retrieval-Augmented Generation (RAG)**, and a **Proposed Hybrid Hierarchical RAG** on domain-specific technical documents.

This repository accompanies the research paper:

> **Comparative Evaluation of Domain-Specific Retrieval-Augmented Generation Pipelines Using Hybrid Hierarchical Retrieval**

---

## Overview

Large Language Models (LLMs) often struggle with domain-specific knowledge due to hallucinations and limited access to specialized information.

This project presents a comprehensive evaluation framework that compares three different approaches for answering technical questions from a domain-specific document corpus.

The evaluated systems include:

* Base LLM (Gemini 2.5 Flash)
* Traditional Dense Retrieval-Augmented Generation (RAG)
* Proposed Hybrid Hierarchical RAG

The proposed Hybrid Hierarchical RAG integrates multiple retrieval strategies to improve retrieval quality and answer faithfulness.

---

# Repository Structure

```
Domain-Specific-RAG-Evaluation
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── architecture/
│   ├── figure1_overall_framework.png
│   ├── figure2_hybrid_rag.png
│   └── figure3_evaluation_framework.png
│
├── dataset/
│   └── dataset_50.json
│
├── pipeline/
│   ├── RAG_Evaluation_Pipeline.ipynb
│   ├── rag_evaluation_pipeline.py
│   └── README.md
│
├── results/
│
└── sample_outputs/
```

---

# Proposed Pipeline

The proposed retrieval pipeline consists of the following stages:

1. PDF Parsing and OCR
2. Parent–Child Hierarchical Chunking
3. Dense Vector Retrieval (ChromaDB)
4. BM25 Sparse Retrieval
5. Reciprocal Rank Fusion (RRF)
6. Metadata-based Score Boosting
7. CrossEncoder Re-ranking
8. Context Construction
9. Gemini 2.5 Flash Response Generation
10. Automatic Evaluation

---

# Architecture

## Overall Framework

<p align="center">
<img src="architecture/figure1_overall_architecture.png" width="900">
</p>

---

## Proposed Hybrid Hierarchical RAG

<p align="center">
<img src="architecture/figure2_advanced_rag.png" width="700">
</p>

---

## Experimental Evaluation Workflow

<p align="center">
<img src="architecture/figure3_evaluation_flow_architecture.png" width="750">
</p>

---

# Benchmark Dataset

The benchmark contains **50 manually curated question-answer pairs** covering multiple reasoning categories from a domain-specific technical textbook.

Question categories include:

* Detailed Parameter / Syntax
* Comparative Analysis
* Multi-Hop Reasoning
* Conceptual Edge Cases
* Needle-in-a-Haystack Retrieval

Each benchmark instance contains:

```
{
    id,
    question_type,
    chapter,
    section,
    page_number,
    question,
    ground_truth_answer,
    verbatim_context
}
```

---

# Evaluation Metrics

## Lexical Metrics

* Precision
* Recall
* F1 Score
* BLEU
* ROUGE-1
* ROUGE-2
* ROUGE-L

---

## Retrieval Metrics

* Context Precision
* Recall@5
* Recall@10
* Hit Rate
* Mean Reciprocal Rank (MRR)

---

## LLM-as-a-Judge Metrics

* Faithfulness
* Correctness
* Relevance

---

## Statistical Analysis

Performance differences between the evaluated pipelines are validated using the **Wilcoxon Signed-Rank Test**.

---

# Technologies Used

* Python
* Google Gemini 2.5 Flash
* LangChain
* ChromaDB
* HuggingFace Embeddings
* Sentence Transformers
* CrossEncoder Re-ranking
* BM25
* PyPDF
* Tesseract OCR
* NLTK
* ROUGE
* SciPy

---

# Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/Domain-Specific-RAG-Evaluation.git

cd Domain-Specific-RAG-Evaluation
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Evaluation

Open either

```
pipeline/RAG_Evaluation_Pipeline.ipynb
```

or

```
pipeline/rag_evaluation_pipeline.py
```

Configure your Gemini API key.

Run the notebook sequentially to reproduce the complete experimental pipeline.

---

# Experimental Workflow

```
Technical PDF
      │
      ▼
PDF Parsing + OCR
      │
      ▼
Knowledge Base Construction
      │
      ▼
Three Independent Pipelines
      │
      ├── Base LLM
      ├── Traditional RAG
      └── Proposed Hybrid Hierarchical RAG
      │
      ▼
Generated Answers
      │
      ▼
Automatic Evaluation
      │
      ▼
Comparative Analysis
```

---

# Reproducibility

This repository provides:

* Complete implementation
* Benchmark dataset
* Experimental pipeline
* Architecture diagrams
* Evaluation methodology

to facilitate reproducible research in domain-specific Retrieval-Augmented Generation.

---


# Contact

**Author:** Rohit

For questions regarding this repository or the accompanying research paper, please open an issue in this repository.

---

# Acknowledgements

This work was developed as part of research on Retrieval-Augmented Generation (RAG) systems for domain-specific question answering and comparative evaluation of modern retrieval pipelines.

## Dataset Usage

This repository is provided to support **research, experimentation, and reproducible evaluation** of Retrieval-Augmented Generation (RAG) systems.

The dataset included in this repository is intended solely for academic and research purposes. Users are responsible for ensuring they have the appropriate rights to access and use any original source materials associated with this work.

If this repository contributes to your research, please cite the accompanying publication and reference this GitHub repository in your work.

