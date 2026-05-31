import pandas as pd
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from torch.utils.data import Dataset
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {
        'accuracy': accuracy_count(labels, preds),
        'f1': f1_score(labels, preds)
    }

def accuracy_count(labels, preds):
    return accuracy_score(labels, preds)

def train_aspect_model(csv_path, model_save_path, aspect_name):
    print(f"\n[+] Training {aspect_name} model...")
    df = pd.read_csv(csv_path)
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    train_texts = df['text'].tolist()
    train_labels = df['label'].tolist()
    
    train_dataset = ReviewDataset(train_texts, train_labels, tokenizer)
    
    model = BertForSequenceClassification.from_pretrained(
        'bert-base-uncased',
        num_labels=2
    )
    
    training_args = TrainingArguments(
        output_dir=f'./results_{aspect_name}',
        num_train_epochs=3,
        per_device_train_batch_size=8,
        warmup_steps=10,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        save_strategy="no"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics
    )
    
    trainer.train()
    model.save_pretrained(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    print(f"[✓] {aspect_name} model saved to {model_save_path}")

# Train all three
train_aspect_model("food_reviews.csv", "./food_model", "food")
train_aspect_model("interior_reviews.csv", "./interior_model", "interior")
train_aspect_model("service_reviews.csv", "./service_model", "service")