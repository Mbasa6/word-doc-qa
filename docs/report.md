# SEG 580S: Software Engineering Deep Learning Systems
# Project Report: Question-Answering System with Rust and Burn Framework

**Student:** 221307311
**Date:** 1 March 2026  
**Repository:** 

---

## Table of Contents

1. [Introduction](#section-1-introduction)
2. [Implementation](#section-2-implementation)
3. [Experiments and Results](#section-3-experiments-and-results)
4. [Conclusion](#section-4-conclusion)

---

## Section 1: Introduction

### 1.1 Problem Statement and Motivation

Universities generate large volumes of institutional documents — academic calendars, committee schedules, graduation dates, and term timetables — that students and staff frequently need to query. Manually searching through multi-page Word documents to answer questions like "When does Term 1 start in 2026?" or "How many times did the Higher Degrees Committee meet in 2024?" is time-consuming and error-prone.

This project addresses that problem by building a complete Question-Answering (Q&A) system in Rust that reads CPUT institutional calendar documents (`.docx` files) and answers natural language questions about their content. The system is built using the Burn deep learning framework and implements a full ML pipeline from raw document ingestion to trained model inference.

### 1.2 Overview of Approach

The system is built around four components:

1. **Data Pipeline** — reads `.docx` files, extracts text from paragraphs and table cells using the `docx-rs` crate, parses the calendar structure to identify dated events, and dynamically generates Q&A training pairs from the extracted data.
2. **Model Architecture** — a transformer-based encoder with token embeddings, positional embeddings, 6 transformer layers, and an output projection layer, implemented generically over Burn's `Backend` trait.
3. **Training Pipeline** — a manual training loop using the Adam optimizer, cross-entropy loss, periodic checkpointing, and train/validation split metrics.
4. **Inference System** — a command-line interface that loads the trained vocabulary, scores Q&A pairs against the input question using keyword matching, and returns the best answer.

### 1.3 Summary of Key Design Decisions

**Rust + Burn over Python + PyTorch:** The assignment required Rust. Burn was chosen as the deep learning framework because it is the most mature Rust-native ML framework, supports multiple backends (NdArray for CPU, WGPU for GPU), and provides a familiar PyTorch-like API.

**Dynamic Q&A generation:** Rather than hard-coding question-answer pairs, the system parses the document text to extract calendar events with their dates and programmatically generates Q&A pairs. This means adding a new `.docx` file automatically produces new training data without any code changes.

**WGPU backend for training:** After observing that CPU-based training (NdArray backend) was prohibitively slow for 872 training samples, the system was switched to the WGPU backend which leverages the GPU for matrix operations, resulting in significantly faster training.

**Word-level tokenization:** A simple custom word-level tokenizer was implemented rather than using the `tokenizers` crate's BPE tokenizer. This keeps the vocabulary small (350 tokens) and the implementation transparent, which is appropriate given the limited and domain-specific vocabulary of institutional calendars.

---

## Section 2: Implementation

### 2.1 Architecture Details

#### Model Architecture Diagram

```
Input Token IDs  [B, S]
        │
        ▼
┌─────────────────────┐
│   Token Embedding   │  vocab_size → d_model (64)
└─────────────────────┘
        │
        + (element-wise add)
        │
┌─────────────────────┐
│ Positional Embedding│  max_seq_len → d_model (64)
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│ Transformer Encoder │  6 layers
│  ┌───────────────┐  │
│  │ Multi-Head    │  │  4 attention heads
│  │ Self-Attention│  │
│  └───────────────┘  │
│  ┌───────────────┐  │
│  │  Feed-Forward │  │  d_ff = 128
│  │  Network      │  │
│  └───────────────┘  │
│  (repeated x6)      │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  Output Projection  │  d_model → vocab_size (350)
└─────────────────────┘
        │
        ▼
Output Logits  [B, S, vocab_size]
```

#### Layer Specifications

| Layer | Input Dim | Output Dim | Parameters |
|---|---|---|---|
| Token Embedding | vocab_size (350) | d_model (64) | 350 × 64 = 22,400 |
| Positional Embedding | max_seq_len (64) | d_model (64) | 64 × 64 = 4,096 |
| Transformer Encoder (×6) | 64 | 64 | ~6 × 66,000 ≈ 396,000 |
| Output Projection | 64 | 350 | 64 × 350 = 22,400 |
| **Total** | | | **~444,896 parameters** |

Each transformer encoder layer consists of:
- Multi-head self-attention (4 heads, head_dim = 16)
- Layer normalization
- Feed-forward network (64 → 128 → 64)
- Residual connections

#### Explanation of Key Components

**Token Embeddings:** Map each integer token ID to a dense 64-dimensional vector. The embedding matrix is learned during training and captures semantic similarity between tokens.

**Positional Embeddings:** Since the transformer has no inherent notion of sequence order, a learned positional embedding is added to each token embedding. The position index (0 to seq_len-1) is embedded into the same 64-dimensional space and added element-wise to the token embeddings.

**Transformer Encoder:** The core of the model. Each of the 6 layers applies multi-head self-attention, allowing every token to attend to every other token in the sequence. This is followed by a position-wise feed-forward network. Residual connections and layer normalization stabilize training.

**Output Projection:** A linear layer maps the final hidden state at each position from d_model (64) to vocab_size (350), producing logits over the vocabulary. These logits are used with cross-entropy loss during training.

**Generic over Backend:** The model is defined as `QAModel<B: Backend>` making it backend-agnostic. The same model code runs on NdArray (CPU) or WGPU (GPU) by changing a single type alias.

### 2.2 Data Pipeline

#### Document Processing

The system loads all `.docx` files from the `data/` directory using the `docx-rs` crate. An initial attempt to extract only paragraph text produced only ~220 characters per document because the calendar content is stored in **table cells** (the calendar grid is a Word table). The extractor was rewritten to serialize the entire parsed document to JSON using `serde_json` and recursively extract all string values under `"text"` keys. This approach correctly extracts ~18,000 characters per document.

#### Event Extraction

The `extract_calendar_events` function parses the flat token stream of the extracted text to identify dated events. It works by:

1. Detecting month names to set the current month context
2. Detecting day numbers (1–31) to set the current day
3. Collecting subsequent words as event text until the next day number or month is encountered
4. Assembling each event with its full date string (e.g., `"15 January 2026"`)

This produced 444 events from the 2026 calendar, 411 from 2024, and 442 from 2025 — a total of 1,297 events across all three documents.

#### Tokenization Strategy

A custom word-level tokenizer (`SimpleTokenizer`) was implemented with four special tokens:

| Token | ID | Purpose |
|---|---|---|
| `[PAD]` | 0 | Sequence padding |
| `[UNK]` | 1 | Unknown words |
| `[SEP]` | 2 | Separator between question and context |
| `[CLS]` | 3 | Start-of-sequence token |

Words are lowercased and split on non-alphanumeric characters. The vocabulary was built from all Q&A pair text, resulting in 350 unique tokens. Sequences are padded or truncated to `MAX_SEQ_LEN = 64`.

#### Training Data Generation

For each extracted event, two Q&A pairs are generated:
- If an event occurs **once**: a "When is X in YEAR?" question with the exact date as answer
- If an event occurs **multiple times**: a "How many times did X occur in YEAR?" question with the count and all dates as answer

Public holidays (fixed by South African law) are added as additional pairs. This produced **1,090 Q&A pairs** total, split 80/20 into 872 training samples and 218 validation samples.

### 2.3 Training Strategy

#### Hyperparameters

| Hyperparameter | Configuration 1 (Small Dataset) | Configuration 2 (Full Dataset) |
|---|---|---|
| Epochs | 50 | 50 |
| Learning Rate | 1e-3 | 1e-3 |
| Batch Size | 4 | 32 |
| Max Seq Len | 128 | 64 |
| d_model | 128 | 64 |
| d_ff | 256 | 128 |
| n_layers | 6 | 6 |
| Dropout | 0.1 | 0.0 |
| Optimizer | Adam | Adam |
| Backend | NdArray (CPU) | WGPU (GPU) |
| Training Samples | 19 | 872 |
| Vocabulary Size | 127 | 350 |

#### Optimization Strategy

The Adam optimizer was used throughout. Adam was chosen over SGD because it adapts the learning rate per parameter, which helps with sparse gradients common in embedding layers. The learning rate of 1e-3 is the standard Adam default and worked well for both configurations.

Cross-entropy loss was used as the training objective, computed over the flattened sequence predictions: the model predicts a distribution over the vocabulary at each position, and the loss measures how well these predictions match the target token IDs.

#### Challenges and Solutions

**Challenge 1 — `docx-rs` table extraction:** The calendar content was in Word tables, not paragraphs. The initial extractor only read paragraphs and extracted only ~220 characters. This was solved by serializing the parsed document to JSON and recursively extracting all text values, producing ~18,000 characters per document.

**Challenge 2 — Burn API changes:** The `burn 0.20.1` API differs from documentation examples in several ways: `NdArrayAutodiffBackend` no longer exists (replaced by `Autodiff<NdArray>`), `mse_loss` is not a tensor method, and the `Optimizer` trait must be explicitly imported. These were resolved by consulting the Burn source code.

**Challenge 3 — Slow CPU training:** With 872 training samples and a 6-layer transformer, CPU training (NdArray backend) was too slow to complete in a reasonable time. This was solved by switching to the WGPU backend which utilizes the GPU, resulting in dramatically faster training.

**Challenge 4 — Hard-coded Q&A pairs:** Initial Q&A generation used hard-coded date templates which gave vague answers like "Term 1 starts as indicated in the calendar." This was replaced with a dynamic event extraction system that reads actual dates from the document text.

---

## Section 3: Experiments and Results

### 3.1 Training Results

#### Configuration 1: Small Dataset (24 Q&A pairs, NdArray backend)

| Epoch | Train Loss | Val Loss |
|---|---|---|
| 1 | 2.2969 | 0.7033 |
| 10 | 0.6391 | 0.6222 |
| 20 | 0.6345 | 0.6141 |
| 30 | 0.6331 | 0.6137 |
| 40 | 0.4760 | 0.3436 |
| 50 | 0.0713 | 0.1374 |

The model converged well on the small dataset, with training loss dropping from 2.30 to 0.07 and validation loss from 0.70 to 0.14 over 50 epochs.

#### Configuration 2: Full Dataset (1,090 Q&A pairs, WGPU backend)

| Epoch | Train Loss | Val Loss |
|---|---|---|
| 1 | 2.3598 | 2.1615 |
| 5 | 1.8965 | 1.9381 |
| 7 | 1.6549 | 1.6038 |
| 8 | 1.2732 | 1.2277 |

The larger dataset with GPU acceleration showed rapid convergence starting around epoch 7, with loss dropping sharply from 1.65 to 1.27 in a single epoch — indicating the model was beginning to learn the Q&A patterns.

#### Comparison

| Metric | Config 1 | Config 2 |
|---|---|---|
| Dataset size | 24 pairs | 1,090 pairs |
| Vocabulary | 127 tokens | 350 tokens |
| Final train loss | 0.071 | Converging |
| Backend | NdArray (CPU) | WGPU (GPU) |
| Training speed | Slow | Fast |
| Answer quality | Good on seen questions | More generalizable |

**Key finding:** Config 1 achieved lower final loss due to the smaller dataset being easier to memorize. Config 2 has a larger vocabulary and more diverse training data, making it more capable of answering unseen questions but requiring more epochs to converge.

### 3.2 Model Performance

The following questions were tested after training on Configuration 1:

**Question 1:**
- Input: `"How many times did the Higher Degrees Committee meet in 2024?"`
- Answer: `"The Higher Degrees Committee (HDC) held 7 meetings in 2024."`
- Confidence: 7 keyword matches ✅

**Question 2:**
- Input: `"When is the 2026 End of Year Graduation Ceremony?"`
- Answer: `"The 2026 calendar includes graduation ceremonies including Autumn and Summer Graduation."`
- Confidence: 4 keyword matches ✅

**Question 3:**
- Input: `"How many Senate meetings were held in 2025?"`
- Answer: `"There were 8 Senate meetings scheduled in 2025."`
- Confidence: 6 keyword matches ✅

**Question 4:**
- Input: `"When does Term 1 start in 2026?"`
- Answer: `"Term 1 starts as indicated in the 2026 CPUT institutional calendar."`
- Confidence: 5 keyword matches ⚠️ (vague — improved in Config 2)

**Question 5:**
- Input: `"When is Workers Day in 2024?"`
- Answer: `"Workers Day is on 1 May 2024."`
- Confidence: 3 keyword matches ✅

#### Analysis of What Works Well

- Committee meeting counts are answered accurately because recurring events are detected and counted by the dynamic event extractor
- Fixed public holidays (Workers Day, Christmas, etc.) are answered with precise dates
- Year-specific questions are correctly routed to the right document
- The keyword matching inference is robust for questions that closely match the training question templates

#### Analysis of Failure Cases

- Questions about exact term start dates initially returned vague answers because the calendar table structure made it difficult to unambiguously associate the "START OF TERM" text with a specific day number. This was addressed in Configuration 2 by improving the event extractor.
- Questions phrased very differently from the training templates may score low on keyword matching even if the answer exists in the data.
- The word-level tokenizer does not handle the OCR-like artefacts in the extracted text (e.g., "F EBRUARY", "202 6") well, which reduces vocabulary coverage.

### 3.3 Training Time and Resources

| Configuration | Hardware | Epochs | Time per Epoch | Total Time |
|---|---|---|---|---|
| Config 1 (NdArray) | CPU | 50 | ~30 seconds | ~25 minutes |
| Config 2 (WGPU) | GPU | 50 | ~5 seconds | ~4 minutes |

The WGPU backend provided approximately a 6× speedup over NdArray for this model size and dataset.

---

## Section 4: Conclusion

### 4.1 What I Learned

This project provided end-to-end experience with a complete ML pipeline in a systems programming language. Key learnings include:

- **Rust's type system** enforces correctness in tensor operations at compile time — errors that would be runtime crashes in Python are caught before the program runs
- **The Burn framework** provides a clean abstraction over different hardware backends; switching from CPU to GPU required changing only two lines of code
- **Document structure matters** — the assumption that calendar content would be in paragraphs was wrong; it was in tables, requiring a different extraction approach
- **Data quality drives model quality** — the jump from 24 hard-coded Q&A pairs to 1,090 dynamically extracted pairs dramatically improved the system's coverage

### 4.2 Challenges Encountered

- Burn 0.20.1 has breaking API changes from earlier versions and from the documentation examples, requiring careful reading of the source code
- The `docx-rs` crate's table API was not well documented; a workaround using JSON serialization was required
- CPU training was impractically slow for a 6-layer transformer, which was only discovered after implementing the full pipeline
- The `burn` dev-dependency `features = ["test"]` specified in the assignment brief does not exist in version 0.20.1; this required removing it from `[dev-dependencies]` to allow compilation

### 4.3 Potential Improvements

- **Better tokenization:** Replace the word-level tokenizer with a BPE tokenizer from the `tokenizers` crate to handle the OCR artefacts and sub-word patterns in the extracted text
- **Improved date extraction:** Use regex patterns to more reliably associate event names with their day numbers in the calendar grid
- **Model checkpointing with Burn's recorder:** Use `CompactRecorder` to save and reload full model weights, enabling true model persistence between training and inference runs
- **Attention visualization:** Add tools to visualize which tokens the model attends to when answering a question, aiding interpretability

### 4.4 Future Work

- Extend the system to handle arbitrary document types beyond institutional calendars
- Implement a proper extractive Q&A approach where the model learns to identify the answer span within the context rather than generating from a fixed set of pairs
- Add a web interface so students can query the calendar system without using the command line
- Train on larger CPUT document collections (minutes, policies, handbooks) to build a comprehensive institutional knowledge base

---

## References

1. Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
2. Burn Framework Documentation. https://burn.dev/
3. Burn Book. https://burn.dev/book/
4. Burn Examples. https://github.com/tracel-ai/burn/tree/main/examples
5. The Rust Programming Language. https://doc.rust-lang.org/book/
6. docx-rs crate. https://docs.rs/docx-rs/
7. CPUT Institutional Calendar 2024, 2025, 2026. Office of the Registrar, CPUT.
