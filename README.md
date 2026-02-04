# Fine-Tuning Transformer Models for Question Answering

A comprehensive implementation of fine-tuning BERT-based transformer models for extractive question answering using the Stanford Question Answering Dataset (SQuAD v1.1).

## 📋 Overview

This project demonstrates how to fine-tune a pre-trained BERT model for question answering tasks. Unlike classification tasks that predict a single label, question answering models interpret both a question and its context to extract specific answer spans by predicting the start and end positions of the answer text.

## 🎯 Key Features

- Fine-tuning of `bert-base-uncased` model on SQuAD v1.1 dataset
- Comprehensive data preprocessing and tokenization pipeline
- Training with Hugging Face Trainer API
- Model evaluation using standard QA metrics (Exact Match and F1 Score)
- Custom question-context inference examples
- Detailed implementation walkthrough

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- PyTorch
- CUDA-compatible GPU (recommended) or CPU

### Installation

Install the required dependencies:

```bash
pip install transformers datasets evaluate torch
```

## 📊 Dataset

This project uses the **SQuAD v1.1** (Stanford Question Answering Dataset):
- **Training set**: 87,599 question-answer pairs
- **Validation set**: 10,570 question-answer pairs
- **Source**: Loaded via Hugging Face `datasets` library

Each example contains:
- `context`: A passage of text
- `question`: A question about the context
- `answers`: The answer text and its start position in the context

## 🏗️ Architecture

The model architecture consists of:
- **Base Model**: BERT (bert-base-uncased)
- **Task Head**: Question Answering head with start and end position classifiers
- **Tokenizer**: BERT WordPiece tokenizer with stride for handling long contexts

## 🔧 Implementation Steps

### 1. Environment Setup
Import necessary libraries and configure the environment.

### 2. Load and Explore Dataset
Load the SQuAD dataset and examine its structure.

### 3. Data Preprocessing
- Tokenize question-context pairs
- Handle answer span positioning
- Implement stride-based truncation for long contexts
- Map tokenized positions to original context

### 4. Model Configuration
Load the pre-trained `AutoModelForQuestionAnswering` model from Hugging Face.

### 5. Fine-Tuning
Configure training arguments:
- Learning rate: `3e-5`
- Batch size: `16` (train and eval)
- Epochs: `2`
- Weight decay: `0.01`

### 6. Evaluation
Evaluate the model using:
- Exact Match (EM) score
- F1 score
- Custom test examples

### 7. Inference
Test the model on custom question-context pairs.

## 📈 Results

### Performance Metrics

| Metric | Score |
|--------|-------|
| **Exact Match (EM)** | 71.15% |
| **F1 Score** | 80.97% |
| **Final Validation Loss** | 1.00 |

### Training Progress

- **Initial Training Loss** (Step 500): ~2.24
- **Final Training Loss**: ~0.70-0.75
- The model showed steady convergence with no significant overfitting
- Successfully generalized to custom test examples beyond training data

## 💻 Usage

### Training the Model

```python
# Load dataset
from datasets import load_dataset
dataset = load_dataset("squad")

# Load model and tokenizer
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
model = AutoModelForQuestionAnswering.from_pretrained("bert-base-uncased")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Preprocess and train (see notebook for full implementation)
trainer.train()
```

### Making Predictions

```python
# Define custom question and context
question = "What is the capital of France?"
context = "Paris is the capital and most populous city of France."

# Tokenize and predict
inputs = tokenizer(question, context, return_tensors="pt", 
                   truncation=True, max_length=512)
outputs = model(**inputs)

# Extract answer
start = outputs.start_logits.argmax()
end = outputs.end_logits.argmax()
answer = tokenizer.decode(inputs["input_ids"][0][start:end+1], 
                         skip_special_tokens=True)
```

## 💾 Model Checkpoints & Saving

### Automatic Checkpoint Saving

During training, the Trainer API automatically saves checkpoints to `./qa_model/`. Each checkpoint contains:
- `pytorch_model.bin` - Model weights
- `config.json` - Model configuration
- `tokenizer_config.json` - Tokenizer settings
- `training_args.bin` - Training parameters
- `optimizer.pt` & `scheduler.pt` - Training state

### Loading a Trained Model

```python
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

# Load from checkpoint
model = AutoModelForQuestionAnswering.from_pretrained("./qa_model/checkpoint-XXXX")
tokenizer = AutoTokenizer.from_pretrained("./qa_model/checkpoint-XXXX")

# Or load the final model
model = AutoModelForQuestionAnswering.from_pretrained("./qa_model")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
```

### Saving the Final Model

```python
# Save model after training
model.save_pretrained("./qa_model_final")
tokenizer.save_pretrained("./qa_model_final")

# Save to Hugging Face Hub (optional)
model.push_to_hub("your-username/bert-squad-qa")
tokenizer.push_to_hub("your-username/bert-squad-qa")
```

## 📁 Project Structure

### Current Files
```
.
├── QA_FineTuning_SQuAD_ShUvo.ipynb  # Main implementation notebook
└── README.md                         # Project documentation
```


**⚠️ Important**: The `qa_model/` directory does not exist yet. It will be automatically created when you execute the training cells in the notebook. Run cells 1-20 to train the model and generate checkpoints.

## 🔍 Key Differences: QA vs Classification

| Aspect | Classification | Question Answering |
|--------|---------------|-------------------|
| **Output** | Single label from fixed classes | Specific text span from context |
| **Task Complexity** | Label prediction | Context understanding + span extraction |
| **Model Output** | Class probabilities | Start and end position logits |
| **Evaluation** | Accuracy, F1 (per class) | Exact Match, F1 (per answer) |

## 🛠️ Technical Stack

- **Framework**: Hugging Face Transformers
- **Model**: BERT (bert-base-uncased)
- **Dataset Library**: Hugging Face Datasets
- **Training**: Hugging Face Trainer API
- **Evaluation**: Hugging Face Evaluate
- **Deep Learning**: PyTorch

## 🎓 Learning Outcomes

This project demonstrates:
- Understanding of transformer architecture for QA tasks
- Hands-on experience with BERT fine-tuning
- Data preprocessing techniques for span-based tasks
- Model training and evaluation workflows
- Practical deployment of NLP models

## ⚠️ Challenges & Solutions

- **GPU Limitations**: Training performed on Google Colab and Kaggle to leverage free GPU resources
- **Long Context Handling**: Implemented stride-based truncation to handle contexts exceeding max token length
- **Resource Management**: Optimized batch sizes and training parameters for available compute

## 📚 References

- [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)

## 📝 License

This project is for educational purposes.

## 👤 Author

**MD. MEHEDI HASAN SHUVO**

*CSE Student at AIUB | Aspiring AI Engineer & Researcher*

## 🤝 Acknowledgments

- Stanford NLP Group for the SQuAD dataset
- Hugging Face for the Transformers library
- Course instructors and materials from Ostad

---

*Project completed as part of the Fine-Tuning Transformer Models for Question Answering coursework.*
