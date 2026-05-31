from transformers import BertTokenizer, BertForSequenceClassification
import torch

print("[Loading models...]")
food_model, food_tokenizer = BertForSequenceClassification.from_pretrained("./food_model"), BertTokenizer.from_pretrained("./food_model")
interior_model, interior_tokenizer = BertForSequenceClassification.from_pretrained("./interior_model"), BertTokenizer.from_pretrained("./interior_model")
service_model, service_tokenizer = BertForSequenceClassification.from_pretrained("./service_model"), BertTokenizer.from_pretrained("./service_model")

food_model.eval()
interior_model.eval()
service_model.eval()

def predict_sentiment(text, model, tokenizer):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        return probs[0][1].item()  # prob of positive (label=1)

def analyze_review(review_text):
    food_score = predict_sentiment(review_text, food_model, food_tokenizer)
    interior_score = predict_sentiment(review_text, interior_model, interior_tokenizer)
    service_score = predict_sentiment(review_text, service_model, service_tokenizer)
    return {
        "food": food_score,
        "interior": interior_score,
        "service": service_score
    }