
from langchain_core.documents import Document
 
#from langchain_community.retrievers import BM25Retriever
import numpy as np
from fastembed import TextEmbedding




texts = [
    "Returns: items can be returned within 30 days of delivery if unused and in original packaging. Refunds are issued to the original payment method within 5-7 business days after we receive the item.",
    "Shipping: standard delivery takes 3-5 business days. Express delivery takes 1-2 business days and costs an extra $12. Orders over $50 ship free with standard delivery.",
    "Order tracking: after your order ships you receive an email with a tracking number. You can also check the status in your account under My Orders.",
    "Payment: we accept Visa, Mastercard, PayPal and Apple Pay. Your card is charged when the order is placed. We do not accept cash on delivery.",
    "Cancellation: an order can be cancelled free of charge before it ships. After it ships, you must wait for delivery and use the returns process.",
    "Damaged or wrong items: if your item arrives damaged or is not what you ordered, contact support within 7 days of delivery with a photo. We send a replacement or a full refund.",
    "International shipping: we ship to over 40 countries. International delivery takes 7-14 business days. Customs duties and import taxes are paid by the customer.",
    "Warranty: electronics carry a 12-month manufacturer warranty. Warranty does not cover accidental damage or water damage.",
    "Gift cards: gift cards never expire, can be used on any product, and cannot be exchanged for cash or refunded.",
    "Support hours: our support team is available Monday to Friday, 9:00-18:00 (UTC+0). Outside these hours, messages are answered the next business day.",
]
docs = [Document(page_content=t, metadata={"id": i}) for i, t in enumerate(texts)]
'''

 
#Vector Store
import re

STOP = {"a","an","the","is","are","was","were","do","does","did","i","we","you","my","me",
        "it","its","of","to","in","on","at","for","and","or","how","what","can","s",
        "with","by","be","if","as","this","that","our","your"}

def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w

def preprocess(text):
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

 
retriever = BM25Retriever.from_documents(docs, k=2, preprocess_func=preprocess)'''

texts = [
    "Returns: items can be returned within 30 days of delivery if unused and in original packaging. Refunds are issued to the original payment method within 5-7 business days after we receive the item.",
    "Shipping: standard delivery takes 3-5 business days. Express delivery takes 1-2 business days and costs an extra $12. Orders over $50 ship free with standard delivery.",
    "Order tracking: after your order ships you receive an email with a tracking number. You can also check the status in your account under My Orders.",
    "Payment: we accept Visa, Mastercard, PayPal and Apple Pay. Your card is charged when the order is placed. We do not accept cash on delivery.",
    "Cancellation: an order can be cancelled free of charge before it ships. After it ships, you must wait for delivery and use the returns process.",
    "Damaged or wrong items: if your item arrives damaged or is not what you ordered, contact support within 7 days of delivery with a photo. We send a replacement or a full refund.",
    "International shipping: we ship to over 40 countries. International delivery takes 7-14 business days. Customs duties and import taxes are paid by the customer.",
    "Warranty: electronics carry a 12-month manufacturer warranty. Warranty does not cover accidental damage or water damage.",
    "Gift cards: gift cards never expire, can be used on any product, and cannot be exchanged for cash or refunded.",
    "Support hours: our support team is available Monday to Friday, 9:00-18:00 (UTC+0). Outside these hours, messages are answered the next business day.",
]
 
class EmbeddingRetriever:
    def __init__(self, texts, k=2, model="BAAI/bge-small-en-v1.5"):
        self.k = k
         
        self.docs = [Document(page_content=t, metadata={"id": i}) for i, t in enumerate(texts)]

        self.model = TextEmbedding(model_name=model)
        vecs = np.array(list(self.model.embed(texts)))
        self.vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def invoke(self, query: str):
        q = np.array(list(self.model.embed([query])))[0]
        q = q / np.linalg.norm(q)
        scores = self.vecs @ q                     # cosine similarity
        top = np.argsort(-scores)[: self.k]
        return [self.docs[i] for i in top]

retriever = EmbeddingRetriever(texts, k=2)