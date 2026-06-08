# Smart Recruitment Intelligence Platform (Advanced Resume Screening)

An advanced AI-powered Recruitment Assistant designed to screen, extract profile milestones, rank, and provide deep explainability metrics for candidates against a Job Description. 

This platform leverages PyTorch deep learning models (implementing custom Multi-Head Attention and Sinusoidal Positional Encodings from scratch) to perform text classification and analyze document representations, combined with natural language processing similarity metrics.

---

## 🏗️ System Architecture

The application is built on top of a highly modular, decoupled architecture:

```
[Job Description] & [Candidate Resumes] (PDF/TXT)
                      ↓
           [Information Extraction Engine] (regex & rule-based parser)
                      ↓
       ┌──────────────┴──────────────┐
       ▼                             ▼
[Similarity Engine]        [Self-Attention Neural Network] (PyTorch)
  - Skill Match %            - Token Embedding Matrix
  - Experience Match %       - Manual Sinusoidal Positional Encoding
  - Project Match %          - Multi-Head Attention (heads = 2, 4, 8)
       │                     - Category Classification logits
       │                             │
       └──────────────┬──────────────┘
                      ▼
            [Candidate Ranking Engine] (Composite Match %)
                      ↓
          [Explainability Dashboard] & [PDF Hiring Reports]
```

### Module Descriptions
1. **`engine.py` (Parser & Similarity Engine)**: Extracts candidate skills, education history, years of experience, projects, and certifications from text. Computes Skill, Experience, and Project matches, producing a weighted Composite Score.
2. **`model.py` (PyTorch Attention Engine)**: Contains the custom deep learning models. Implements manual sinusoidal positional encoding, parameterized Multi-Head Attention (MHA), model training comparison, and semantic attention head focus analysis.
3. **`explain.py` (Explainability & PDF Exporter)**: Computes word-level self-attention heatmaps, overlays high-contrast indigo background opacity highlights on resume text, extracts sentence matching evidence, and generates professional PDF Hiring Reports.
4. **`app.py` (Streamlit Dashboard)**: Core user interface featuring top-level navigation tabs, database KPIs, interactive plotly attention heatmaps, and results exporter.

---

## 🧠 Core Algorithmic Details

### 1. Manual Positional Encoding
To make self-attention aware of word ordering (since raw attention is permutation-invariant), we manually implement Sinusoidal Positional Encoding added directly to token embeddings:
$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

### 2. Custom Multi-Head Attention (MHA)
Our PyTorch-native MHA projects query ($Q$), key ($K$), and value ($V$) vectors across a variable number of heads ($h=2, 4, 8$). It performs scaled dot-product attention:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
We extract the internal attention matrices to plot token-to-token attention weight heatmaps in the dashboard.

### 3. Section Order Sensitivity Proof
We prove that token order affects the model representation (order awareness) by feeding two versions of a resume:
* **Version 1**: `Skills` $\to$ `Experience` $\to$ `Education`
* **Version 2**: `Education` $\to$ `Experience` $\to$ `Skills`
When Positional Encodings are enabled, the cosine similarity of the document representations is less than 1.0 (e.g., ~0.9999), demonstrating positional awareness. When positional encodings are disabled, the cosine similarity is exactly 1.000000, proving that standard self-attention + mean pooling is permutation-invariant.

### 4. Attention Head Focus Analysis
We map which attention heads focus on which semantic categories (Skills, Experience, Education, Certifications). We tag resume tokens and average the attention weight vectors pointing *towards* tokens in each category for every head:
$$\text{HeadScore}_{h, c} = \frac{1}{|T_c|} \sum_{t \in T_c} \bar{A}_{h, t}$$
where $T_c$ is the set of tokens belonging to category $c$, and $\bar{A}_{h, t}$ is the average attention weight of head $h$ directed at token $t$.

---

## 🎨 Premium Sidebar-less Dashboard UI

The user interface follows strict professional design principles:
* **No Sidebar Layout**: Hides the default Streamlit sidebar and collapse control using CSS injections to avoid clutter.
* **Top-level Tabs**: Clean, intuitive top navigation row.
* **Theme & Colors**: Customized to a premium Dark Slate (`#0F172A`), Slate Card (`#1E293B`), and Indigo Accent (`#6366F1`) scheme.
* **Box Fit Constraints**: All text wrappers and code blocks are configured with `word-wrap: break-word` and tables are enclosed in `overflow-x: auto` containers to prevent overlapping or spilling outside card boundaries.

---

## 🚀 Setup & Execution Instructions

### Prerequisites
Ensure Python 3.8+ is installed on your system.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: If `wordcloud` fails to compile due to local C compilers, our code automatically falls back to a custom matplotlib-based cloud generator, ensuring smooth execution in all environments).*

### 2. Generate Mock Resume Database
Run the pre-generator script to construct candidate resume PDFs/TXTs and Job Descriptions:
```bash
python3 generate_mock_data.py
```
This creates sample resumes under `data/resumes/` and job descriptions under `data/jds/`.

### 3. Run Verification Tests
Verify all mathematical proofs, PyTorch tensors, similarities, and PDF generators:
```bash
python3 verify_system.py
```

### 4. Launch the Dashboard
Run the Streamlit web application:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🧪 Verification Logs Check
Our automated verification pipeline checks:
* ✓ Text parsing from PDFs and TXT files.
* ✓ Correct bounds for Similarity metrics (0–100%).
* ✓ Math and dimensions of Sinusoidal Positional Encodings.
* ✓ Section order permutation effects (with PE vs. without PE).
* ✓ Multi-head semantic focus calculations.
* ✓ ReportLab PDF file building.
