import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import re
import collections

# Vocabulary Helper
class SimpleTokenizer:
    def __init__(self, vocab_words=None):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2
        
        if vocab_words:
            self.build_vocab(vocab_words)

    def build_vocab(self, texts):
        words_freq = collections.Counter()
        for text in texts:
            words = self._tokenize(text)
            words_freq.update(words)
            
        # Add words that appear at least once
        for word, _ in words_freq.most_common(5000):
            if word not in self.word2idx:
                self.word2idx[word] = self.vocab_size
                self.idx2word[self.vocab_size] = word
                self.vocab_size += 1

    def _tokenize(self, text):
        # Clean and split into alphanumeric tokens
        text = text.lower()
        return re.findall(r'\b\w+\b', text)

    def encode(self, text, max_len=128):
        tokens = self._tokenize(text)
        ids = []
        for token in tokens:
            ids.append(self.word2idx.get(token, self.word2idx["<UNK>"]))
        
        # Pad or truncate
        if len(ids) < max_len:
            ids = ids + [self.word2idx["<PAD>"]] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
        return ids

    def decode(self, ids):
        return [self.idx2word.get(idx, "<UNK>") for idx in ids if idx != self.word2idx["<PAD>"]]


# Task 5: Positional Encoding (Implemented Manually)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        self.d_model = d_model
        
        # Create constant PE matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register buffer so it is saved/loaded with model, but not trained
        self.register_buffer('pe', pe.unsqueeze(0)) # Shape: (1, max_len, d_model)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        # Add positional embedding to token embeddings
        x = x + self.pe[:, :seq_len, :]
        return x


# Task 4 & Bonus 1: Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Query, Key, Value projection layers
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Final output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Saved attention weights for visualization
        self.attention_weights = None

    def forward(self, x, mask=None):
        # x shape: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.size()
        
        # 1. Project Q, K, V
        # Q, K, V shape: (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k)
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # Q, K, V shape: (batch_size, num_heads, seq_len, d_k)
        
        # 2. Scaled Dot-Product Attention
        # Scores shape: (batch_size, num_heads, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attn_weights = F.softmax(scores, dim=-1)
        self.attention_weights = attn_weights # Save for explainability module
        
        # Context shape: (batch_size, num_heads, seq_len, d_k)
        context = torch.matmul(attn_weights, V)
        
        # 3. Concatenate and project
        # Transpose and reshape back: (batch_size, seq_len, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.out_proj(context)
        return output, attn_weights


# Complete Self-Attention Model (Embedding -> MHA -> Classification)
class SelfAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=64, num_heads=4, num_classes=5, max_len=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len)
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, use_pos_encoding=True):
        # x shape: (batch_size, seq_len)
        x_emb = self.embedding(x) # (batch_size, seq_len, d_model)
        
        if use_pos_encoding:
            x_emb = self.pos_encoder(x_emb)
            
        # Attention
        attn_out, attn_weights = self.mha(x_emb)
        x_norm = self.layer_norm(attn_out + x_emb) # Residual connection + LayerNorm
        
        # Pooling over sequence length (Mean pooling)
        pooled = torch.mean(x_norm, dim=1) # (batch_size, d_model)
        
        # Classification
        out = F.relu(self.fc1(self.dropout(pooled)))
        logits = self.fc2(out)
        return logits, attn_weights, pooled


# Task 5 Proof: Order sensitivity verification
def prove_order_effects(model, tokenizer, skills_text, exp_text, edu_text, max_len=128):
    """
    Proves that token order affects the model representation due to Positional Encodings.
    Creates two versions:
    - Version 1: Skills followed by Experience followed by Education
    - Version 2: Education followed by Experience followed by Skills
    """
    model.eval()
    
    text_v1 = f"{skills_text} {exp_text} {edu_text}"
    text_v2 = f"{edu_text} {exp_text} {skills_text}"
    
    ids_v1 = torch.tensor([tokenizer.encode(text_v1, max_len=max_len)])
    ids_v2 = torch.tensor([tokenizer.encode(text_v2, max_len=max_len)])
    
    with torch.no_grad():
        # 1. With Positional Encodings
        _, _, pooled_pe_v1 = model(ids_v1, use_pos_encoding=True)
        _, _, pooled_pe_v2 = model(ids_v2, use_pos_encoding=True)
        
        # 2. Without Positional Encodings
        _, _, pooled_no_pe_v1 = model(ids_v1, use_pos_encoding=False)
        _, _, pooled_no_pe_v2 = model(ids_v2, use_pos_encoding=False)
        
        # Calculate Cosine Similarities
        cos_pe = F.cosine_similarity(pooled_pe_v1, pooled_pe_v2).item()
        cos_no_pe = F.cosine_similarity(pooled_no_pe_v1, pooled_no_pe_v2).item()
        
    return {
        "with_positional_encoding_similarity": cos_pe,
        "without_positional_encoding_similarity": cos_no_pe,
        "proof_success": cos_pe < 0.99999 and (1.0 - cos_pe) > 1e-7 and abs(cos_no_pe - 1.0) < 1e-5
    }


# Bonus 3: Analyze which head focuses on what semantic category
def analyze_head_focus(attn_weights, decoded_tokens, skills_db):
    """
    For a single sentence/resume, determines which head focuses on what category.
    Categories: Skills, Experience, Education, Certifications.
    attn_weights shape: (1, num_heads, seq_len, seq_len)
    """
    # attn_weights averaged over queries: (num_heads, seq_len)
    avg_attn = attn_weights[0].mean(dim=1).cpu().detach().numpy() # shape: (num_heads, seq_len)
    num_heads = avg_attn.shape[0]
    seq_len = len(decoded_tokens)
    
    # Categories definition
    edu_kws = ["university", "college", "degree", "bs", "ms", "phd", "btech", "mtech", "mba", "school", "education"]
    cert_kws = ["certified", "aws", "pmp", "scrum", "cissp", "certificate", "shrm"]
    exp_kws = ["years", "yrs", "experience", "lead", "senior", "manager", "director", "total", "worked"]
    
    head_scores = {h: {"Skills": 0.0, "Experience": 0.0, "Education": 0.0, "Certifications": 0.0, "Other": 0.0} for h in range(num_heads)}
    
    for h in range(num_heads):
        total_weight = 0.0
        for idx, token in enumerate(decoded_tokens):
            if idx >= avg_attn.shape[1]:
                break
                
            weight = avg_attn[h, idx]
            total_weight += weight
            
            # Classify token
            is_skill = token in skills_db or token.lower() in skills_db
            is_edu = any(kw in token for kw in edu_kws)
            is_cert = any(kw in token for kw in cert_kws)
            is_exp = any(kw in token for kw in exp_kws) or (token.isdigit() and len(token) == 1) # small digits are often years
            
            if is_skill:
                head_scores[h]["Skills"] += weight
            elif is_cert:
                head_scores[h]["Certifications"] += weight
            elif is_edu:
                head_scores[h]["Education"] += weight
            elif is_exp:
                head_scores[h]["Experience"] += weight
            else:
                head_scores[h]["Other"] += weight
                
        # Normalize scores by sum of weights in this seq
        for cat in head_scores[h]:
            if total_weight > 0:
                head_scores[h][cat] /= total_weight
                
    # Determine dominant head for each category
    focus_summary = {}
    categories = ["Skills", "Experience", "Education", "Certifications"]
    for cat in categories:
        best_head = max(range(num_heads), key=lambda h: head_scores[h][cat])
        focus_summary[cat] = {
            "head": best_head,
            "score": float(head_scores[best_head][cat])
        }
        
    return head_scores, focus_summary


# Training function to compare Heads = 2, 4, 8 (Bonus 1)
def train_and_compare_models(resumes_data, categories_map, d_model=64, epochs=15):
    """
    Trains models with num_heads = 2, 4, 8 on the parsed resumes data
    and logs performance metrics.
    """
    # 1. Build Vocabulary
    texts = [r["raw_text"] for r in resumes_data]
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(texts)
    
    # 2. Prepare Dataset
    X = []
    y = []
    category_to_label = {cat: idx for idx, cat in enumerate(categories_map)}
    
    for r in resumes_data:
        X.append(tokenizer.encode(r["raw_text"], max_len=128))
        label_name = r["category"] if r["category"] in category_to_label else categories_map[0]
        y.append(category_to_label[label_name])
        
    X_tensor = torch.tensor(X, dtype=torch.long)
    y_tensor = torch.tensor(y, dtype=torch.long)
    
    results = {}
    
    # We will run 3 configurations
    configs = [2, 4, 8]
    
    for heads in configs:
        model = SelfAttentionClassifier(
            vocab_size=tokenizer.vocab_size, 
            d_model=d_model, 
            num_heads=heads, 
            num_classes=len(categories_map), 
            max_len=128
        )
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        history = {"loss": [], "accuracy": []}
        
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            logits, _, _ = model(X_tensor)
            loss = criterion(logits, y_tensor)
            loss.backward()
            optimizer.step()
            
            # Calculate accuracy
            preds = torch.argmax(logits, dim=1)
            acc = (preds == y_tensor).float().mean().item()
            
            history["loss"].append(float(loss.item()))
            history["accuracy"].append(float(acc))
            
        results[heads] = {
            "model": model,
            "history": history,
            "final_accuracy": history["accuracy"][-1],
            "final_loss": history["loss"][-1]
        }
        
    return tokenizer, results
