# 🤖 E-Commerce Customer Support Chatbot using LLMs

An intelligent customer support chatbot powered by Large Language Models (LLMs), designed to automate customer service for an e-commerce platform. The chatbot understands user queries and generates relevant responses related to orders, payments, refunds, deliveries, and account management.

The project explores **Parameter-Efficient Fine-Tuning (PEFT)** using LoRA and QLoRA, evaluates model performance, and optimizes inference using vLLM. A conversational interface is developed with Streamlit and deployed using Docker.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Objectives](#-objectives)
- [Dataset](#-dataset)
- [Base Model](#-base-model)
- [Project Workflow](#-project-workflow)
- [Technologies](#-technologies)
- [Model Training](#-model-training)
- [Model Evaluation](#-model-evaluation)
- [Inference Optimization](#-inference-optimization)
- [Application Interface](#-application-interface)
- [Docker Deployment](#-docker-deployment)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Future Improvements](#-future-improvements)
- [Authors](#-authors)

---

## 🎯 Project Overview

Customer support is an essential part of e-commerce platforms. Handling large volumes of customer requests manually can be time-consuming and expensive.

This project aims to build an intelligent chatbot capable of automating customer support using an instruction-tuned Large Language Model.

The chatbot is fine-tuned on customer support conversations to improve its ability to understand user requests and provide accurate, coherent, and contextually relevant answers.

The solution combines NLP preprocessing, Transformer architectures, LoRA, QLoRA, model evaluation, optimized inference, and application deployment.

## 🎯 Objectives

The main objectives are:

- Prepare and preprocess a conversational customer support dataset.
- Understand Transformer architectures and Large Language Models.
- Fine-tune a pre-trained LLM using LoRA for 10 epochs.
- Experiment with QLoRA and 4-bit quantization.
- Compare the performance of the original, LoRA, and QLoRA models.
- Evaluate generated responses using automatic and human evaluation metrics.
- Optimize model inference using vLLM.
- Develop a conversational interface using Streamlit.
- Containerize the application using Docker.

---

## 📊 Dataset

**Dataset:** Bitext Customer Support LLM Chatbot Training Dataset

**Source:** Hugging Face

🔗 [Access the dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

The dataset contains approximately **26,872 customer support examples**, covering different categories and user intentions.

Main topics include:

- Order management
- Payment issues
- Refund requests
- Delivery and shipping
- Account management

### Data Preprocessing

The preprocessing pipeline includes:

1. Loading the dataset using Hugging Face Datasets.
2. Exploring categories, intents, and instruction-response pairs.
3. Identifying missing values, duplicates, and inconsistencies.
4. Cleaning and normalizing text.
5. Studying tokenization techniques.
6. Applying the Qwen chat template.
7. Splitting the dataset into training, validation, and testing sets.

### Dataset Splitting

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Testing | 10% |

---

## 🧠 Base Model

**Model:** Qwen2.5-1.5B-Instruct

🔗 [Hugging Face Model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

Qwen2.5-1.5B-Instruct is an instruction-tuned language model used as the foundation of the customer support chatbot.

The original model serves as the baseline for evaluating the improvements achieved through fine-tuning.

---

## 🔄 Project Workflow

The project is divided into five main stages:

### 1. Data Exploration and NLP Preprocessing

- Dataset loading and exploration.
- Data cleaning and normalization.
- Duplicate and missing-value detection.
- Tokenization analysis.
- Conversational formatting using the model's chat template.
- Train, validation, and test split.

### 2. Transformer Architecture and LLM Preparation

Study and experimentation with:

- Transformer architecture.
- Self-Attention mechanism.
- Query, Key, and Value.
- Multi-Head Attention.
- Positional Encoding.
- Encoder-only, Decoder-only, and Encoder-Decoder architectures.
- BERT, GPT, T5, and Qwen.
- Pre-training, Instruction Tuning, and Fine-Tuning.

The original Qwen model is loaded and tested to establish baseline performance.

### 3. Fine-Tuning with LoRA

LoRA (Low-Rank Adaptation) is used to fine-tune the model efficiently without updating all its original parameters.

Key concepts:

- Parameter-Efficient Fine-Tuning (PEFT).
- Low-rank adaptation matrices.
- Rank and Alpha.
- Dropout.
- Hugging Face PEFT.
- TRL and SFTTrainer.

**Training configuration:**
- Model: Qwen2.5-1.5B-Instruct.
- Fine-tuning method: LoRA.
- Number of epochs: 10.
- Monitoring: Training Loss and Validation Loss.

The trained adapters are saved and evaluated on test examples.

### 4. QLoRA and Model Evaluation

QLoRA combines LoRA with 4-bit quantization to reduce GPU memory consumption while maintaining efficient fine-tuning.

**Key concepts:**
- FP16, BF16, and INT4 precision.
- BitsAndBytes.
- NF4 quantization.
- Double Quantization.
- 4-bit model loading.
- LoRA adapters.

The QLoRA model is trained for 10 epochs.

#### Model Comparison

Three configurations are evaluated:

| Model | Description |
|---|---|
| Base Model | Original Qwen2.5-1.5B-Instruct |
| LoRA | Fine-tuned model using LoRA |
| QLoRA | Fine-tuned model using 4-bit quantization and LoRA |

#### Evaluation Metrics

Automatic evaluation:

- **BLEU:** Measures n-gram overlap between generated and reference responses.
- **ROUGE:** Evaluates similarity and content overlap.
- **BERTScore:** Measures semantic similarity using contextual embeddings.

Additional evaluation criteria:

- Training Loss.
- Validation Loss.
- Training time.
- GPU memory consumption.
- Human evaluation.

Human evaluation focuses on:

- Relevance.
- Accuracy.
- Coherence.
- Response quality.
- Hallucination detection.

The final model is selected based on the overall balance between response quality and computational
