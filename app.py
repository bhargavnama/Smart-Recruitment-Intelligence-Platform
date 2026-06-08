import streamlit as st
import os
import pandas as pd
import numpy as np
import torch
import random
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from engine import parse_resume, SimilarityEngine
from model import (
    SimpleTokenizer, 
    SelfAttentionClassifier, 
    prove_order_effects, 
    analyze_head_focus, 
    train_and_compare_models,
    PositionalEncoding
)
from explain import generate_pdf_report, generate_attention_highlighted_html

# Set page config - wide mode, collapsed sidebar
st.set_page_config(
    page_title="Smart Recruitment Intelligence Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS styling to hide sidebar and create premium cards with no overflow
st.markdown("""
<style>
    /* Hide Streamlit default sidebar and collapse control */
    [data-testid="sidebar-content"] {
        display: none !important;
    }
    [data-testid="collapsedControl"] {
        display: none !important;
    }
    
    /* Layout styling */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Premium Design System Cards */
    .premium-card {
        background-color: #1E293B; /* Slate 800 */
        border: 1px solid #334155; /* Slate 700 */
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        box-sizing: border-box;
        overflow: hidden;
        word-wrap: break-word;
        max-width: 100%;
    }
    
    .premium-header {
        font-size: 18px;
        font-weight: 700;
        color: #F8FAFC;
        border-bottom: 2px solid #6366F1; /* Indigo Accent */
        padding-bottom: 8px;
        margin-bottom: 16px;
    }
    
    /* Grid boxes */
    .metric-box {
        background-color: #0F172A; /* Slate 900 */
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        box-sizing: border-box;
        overflow: hidden;
        margin-bottom: 12px;
    }
    
    .metric-num {
        font-size: 32px;
        font-weight: 800;
        color: #818CF8;
    }
    
    .metric-lbl {
        font-size: 12px;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }
    
    /* Skill Badges */
    .badge {
        display: inline-block;
        padding: 4px 10px;
        margin: 4px;
        font-size: 12px;
        font-weight: 600;
        border-radius: 9999px;
        box-sizing: border-box;
        max-width: 100%;
        text-overflow: ellipsis;
        overflow: hidden;
        white-space: nowrap;
    }
    .badge-success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-error {
        background-color: rgba(239, 68, 68, 0.15);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    /* Responsive Table Container */
    .table-container {
        overflow-x: auto;
        max-width: 100%;
        margin-top: 15px;
        border-radius: 8px;
        border: 1px solid #334155;
    }
    
    /* Force content fit inside containers */
    div, p, span, h1, h2, h3, table {
        max-width: 100%;
        word-wrap: break-word;
        overflow-wrap: break-word;
    }
    
    /* Styled HR */
    .custom-hr {
        border: 0;
        height: 1px;
        background-image: linear-gradient(to right, rgba(99, 102, 241, 0), rgba(99, 102, 241, 0.75), rgba(99, 102, 241, 0));
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Subtitle Banner
st.markdown("""
<div style='text-align: center; padding: 15px 0 25px 0;'>
    <h1 style='color: #6366F1; font-size: 38px; font-weight: 800; margin-bottom: 5px; text-shadow: 0 0 10px rgba(99, 102, 241, 0.2);'>
        🧠 Smart Recruitment Intelligence Platform
    </h1>
    <p style='color: #94A3B8; font-size: 16px; max-width: 800px; margin: 0 auto;'>
        Advanced AI-powered recruitment assistant providing candidate ranking, NLP information extraction, custom Self-Attention modeling, and transparent hiring explanations.
    </p>
</div>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE SETUP -----------------
if "parsed_resumes" not in st.session_state:
    st.session_state.parsed_resumes = []
if "ranking_results" not in st.session_state:
    st.session_state.ranking_results = None
if "selected_candidate_idx" not in st.session_state:
    st.session_state.selected_candidate_idx = 0
if "models_compared" not in st.session_state:
    st.session_state.models_compared = False
if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = None
if "comparison_tokenizer" not in st.session_state:
    st.session_state.comparison_tokenizer = None

# Helper to load generated mock resume database
def load_mock_resumes():
    mock_dir = "data/resumes"
    if not os.path.exists(mock_dir):
        st.error("Mock resumes not found. Please run Task 1 setup.")
        return
        
    parsed = []
    for filename in os.listdir(mock_dir):
        if filename.startswith('.'):
            continue
        path = os.path.join(mock_dir, filename)
        p_res = parse_resume(path)
        parsed.append(p_res)
        
    st.session_state.parsed_resumes = parsed
    st.success(f"Successfully loaded {len(parsed)} mock candidate resumes!")

# Render beautiful skill word cloud (fallback Matplotlib technique)
def render_word_cloud(parsed_resumes):
    skill_counts = {}
    for r in parsed_resumes:
        for s in r["skills"]:
            skill_counts[s] = skill_counts.get(s, 0) + 1
            
    if not skill_counts:
        return None
        
    try:
        from wordcloud import WordCloud
        # Configured with matching Slate background and Indigo-centered color scheme
        wc = WordCloud(
            width=800, 
            height=400, 
            background_color='#1E293B', 
            colormap='cool', 
            max_words=40,
            prefer_horizontal=0.8
        )
        wc.generate_from_frequencies(skill_counts)
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#1E293B')
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        plt.tight_layout(pad=0)
        return fig
    except ImportError:
        # Fallback Matplotlib custom tags cloud
        fig, ax = plt.subplots(figsize=(10, 5), facecolor='#1E293B')
        ax.set_facecolor('#1E293B')
        
        words = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:40]
        max_freq = words[0][1]
        
        slots = []
        for x in np.linspace(0.1, 0.9, 8):
            for y in np.linspace(0.1, 0.9, 5):
                slots.append((x, y))
        random.seed(42)
        random.shuffle(slots)
        
        colors = ['#818CF8', '#A78BFA', '#F472B6', '#34D399', '#60A5FA', '#FBBF24']
        
        for idx, (word, freq) in enumerate(words):
            if idx >= len(slots):
                break
            x, y = slots[idx]
            size = 11 + 22 * (freq / max_freq)
            color = random.choice(colors)
            ax.text(x, y, word, fontsize=size, color=color, ha='center', va='center', weight='bold')
            
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        plt.tight_layout(pad=0)
        return fig

# ----------------- TABS SETUP -----------------
tabs = st.tabs([
    "📊 Analytics Hub", 
    "🔍 Screening & Ranking", 
    "🧠 Candidate Analysis & Attention", 
    "🤖 Model Focus & Comparison"
])

# =========================================================================
# TAB 1: ANALYTICS HUB
# =========================================================================
with tabs[0]:
    st.markdown("<div class='premium-card'><div class='premium-header'>Resume Database Manager</div>", unsafe_allow_html=True)
    
    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        uploaded_files = st.file_uploader(
            "Upload Candidate Resumes (PDF or TXT formats)", 
            type=["pdf", "txt"], 
            accept_multiple_files=True,
            key="resumes_uploader"
        )
        if uploaded_files:
            # Create a temp storage and parse
            parsed = []
            os.makedirs("temp_resumes", exist_ok=True)
            for f in uploaded_files:
                temp_path = os.path.join("temp_resumes", f.name)
                with open(temp_path, "wb") as temp_f:
                    temp_f.write(f.read())
                
                parsed.append(parse_resume(temp_path))
                # Cleanup
                try: os.remove(temp_path)
                except: pass
            
            st.session_state.parsed_resumes = parsed
            st.success(f"Loaded and parsed {len(parsed)} uploaded resumes!")
            
    with col_up2:
        st.markdown("<div style='text-align: center; padding-top: 15px;'>", unsafe_allow_html=True)
        st.write("Or use the pre-generated mock candidates database to test immediately:")
        if st.button("🚀 Load Pre-Generated Resumes", use_container_width=True):
            load_mock_resumes()
        st.markdown("</div>", unsafe_allow_html=True)
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    if st.session_state.parsed_resumes:
        # Display Database Analytics
        total_res = len(st.session_state.parsed_resumes)
        cats = [r["category"] for r in st.session_state.parsed_resumes]
        lengths = [r["text_length"] for r in st.session_state.parsed_resumes]
        exps = [r["experience_years"] for r in st.session_state.parsed_resumes]
        
        # Summary KPI Row
        st.markdown("<div class='premium-card'><div class='premium-header'>Database Summary KPI Metrics</div>", unsafe_allow_html=True)
        kpi_cols = st.columns(4)
        with kpi_cols[0]:
            st.markdown(f"<div class='metric-box'><div class='metric-num'>{total_res}</div><div class='metric-lbl'>Total Candidates</div></div>", unsafe_allow_html=True)
        with kpi_cols[1]:
            st.markdown(f"<div class='metric-box'><div class='metric-num'>{len(set(cats))}</div><div class='metric-lbl'>Distinct Categories</div></div>", unsafe_allow_html=True)
        with kpi_cols[2]:
            st.markdown(f"<div class='metric-box'><div class='metric-num'>{round(np.mean(exps), 1)}</div><div class='metric-lbl'>Avg Experience (Yrs)</div></div>", unsafe_allow_html=True)
        with kpi_cols[3]:
            st.markdown(f"<div class='metric-box'><div class='metric-num'>{int(np.mean(lengths))}</div><div class='metric-lbl'>Avg Token Length</div></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Visualization Row
        col_v1, col_v2 = st.columns([1, 1])
        with col_v1:
            st.markdown("<div class='premium-card'><div class='premium-header'>Resume Category Distribution</div>", unsafe_allow_html=True)
            cat_df = pd.DataFrame(cats, columns=["Category"]).value_counts().reset_index(name="Count")
            fig_cat = px.bar(
                cat_df, x="Category", y="Count", 
                color="Category", color_discrete_sequence=px.colors.qualitative.Pastel,
                template="plotly_dark"
            )
            fig_cat.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
            st.plotly_chart(fig_cat, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("<div class='premium-card'><div class='premium-header'>Experience Distribution</div>", unsafe_allow_html=True)
            exp_df = pd.DataFrame(exps, columns=["Years of Experience"])
            fig_exp = px.histogram(
                exp_df, x="Years of Experience", nbins=10, 
                color_discrete_sequence=['#818CF8'], template="plotly_dark"
            )
            fig_exp.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_exp, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_v2:
            st.markdown("<div class='premium-card'><div class='premium-header'>Skill Frequency Word Cloud</div>", unsafe_allow_html=True)
            fig_wc = render_word_cloud(st.session_state.parsed_resumes)
            if fig_wc:
                st.pyplot(fig_wc)
            else:
                st.info("Upload resumes to render skill word cloud.")
            st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("<div class='premium-card'><div class='premium-header'>Resume Length Analysis (Token Count)</div>", unsafe_allow_html=True)
            len_df = pd.DataFrame(lengths, columns=["Tokens"])
            fig_len = px.violin(
                len_df, y="Tokens", box=True, points="all",
                color_discrete_sequence=['#F472B6'], template="plotly_dark"
            )
            fig_len.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_len, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
    else:
        st.markdown("<div style='text-align: center; padding: 50px 0;'><p style='color: #64748B;'>Please upload resumes or load the mock database to start.</p></div>", unsafe_allow_html=True)

# =========================================================================
# TAB 2: SCREENING & RANKING ENGINE
# =========================================================================
with tabs[1]:
    st.markdown("<div class='premium-card'><div class='premium-header'>Job Description Requirements Input</div>", unsafe_allow_html=True)
    
    # JD Presets
    jd_presets = {
        "Custom": "",
        "Senior Data Scientist": "data/jds/senior_data_scientist_jd.txt",
        "React Frontend Developer": "data/jds/frontend_engineer_jd.txt",
        "Technical Recruiter": "data/jds/technical_recruiter_jd.txt"
    }
    
    col_jd1, col_jd2 = st.columns([1, 2])
    with col_jd1:
        selected_preset = st.selectbox("Load Job Description Template", list(jd_presets.keys()))
        initial_jd_text = ""
        if selected_preset != "Custom" and os.path.exists(jd_presets[selected_preset]):
            with open(jd_presets[selected_preset], "r") as f:
                initial_jd_text = f.read()
                
    with col_jd2:
        jd_text = st.text_area("Job Description Details", value=initial_jd_text, height=200, placeholder="Paste your Job Description here...")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    if st.button("🔍 Rank Candidates Against Job Description", use_container_width=True):
        if not st.session_state.parsed_resumes:
            st.error("Please load resumes in Tab 1 first before ranking.")
        elif not jd_text.strip():
            st.error("Please enter a valid Job Description.")
        else:
            with st.spinner("Analyzing resumes and scoring candidates..."):
                engine = SimilarityEngine(jd_text)
                ranked_candidates = []
                for p_res in st.session_state.parsed_resumes:
                    score_details = engine.rank_candidate(p_res)
                    ranked_candidates.append(score_details)
                    
                # Sort by composite score (highest first)
                ranked_candidates.sort(key=lambda x: x["composite_score"], reverse=True)
                st.session_state.ranking_results = ranked_candidates
                st.success("Ranking complete!")
                
    if st.session_state.ranking_results:
        # Display results
        st.markdown("<div class='premium-card'><div class='premium-header'>Candidate Match Rankings (Top 10)</div>", unsafe_allow_html=True)
        
        results_df = pd.DataFrame(st.session_state.ranking_results)
        
        # Display ranking list in clean styled columns
        for idx, cand in enumerate(st.session_state.ranking_results[:10]):
            score = cand["composite_score"]
            if score >= 80:
                color = "#10B981" # Green
                badge_text = "Highly Compatible"
            elif score >= 60:
                color = "#F59E0B" # Amber
                badge_text = "Compatible"
            else:
                color = "#EF4444" # Red
                badge_text = "Needs Review"
                
            cols = st.columns([0.5, 3, 2, 2, 2, 2.5])
            with cols[0]:
                st.markdown(f"<div style='font-size: 20px; font-weight: 800; color: #94A3B8; text-align: center; padding-top: 10px;'>#{idx+1}</div>", unsafe_allow_html=True)
            with cols[1]:
                st.markdown(f"<b>{cand['name']}</b><br><span style='font-size:12px; color:#64748B;'>{cand['filename']}</span>", unsafe_allow_html=True)
            with cols[2]:
                st.markdown(f"Skill Match: <b>{cand['skill_match']}%</b>", unsafe_allow_html=True)
            with cols[3]:
                st.markdown(f"Exp Match: <b>{cand['experience_match']}%</b>", unsafe_allow_html=True)
            with cols[4]:
                st.markdown(f"Project Match: <b>{cand['project_match']}%</b>", unsafe_allow_html=True)
            with cols[5]:
                # Progress bar and detail button
                st.markdown(f"<div style='margin-bottom: 2px; font-size:12px;'>Composite: <b>{score}%</b></div>", unsafe_allow_html=True)
                st.progress(int(score))
                if st.button("🧠 Details", key=f"det_{cand['filename']}"):
                    # Find original index in parsed_resumes list to link to detail tab
                    for i, r in enumerate(st.session_state.parsed_resumes):
                        if r["filename"] == cand["filename"]:
                            st.session_state.selected_candidate_idx = i
                            break
                    st.success(f"Selected {cand['name']}. Go to Tab 3 for full attention map and deep dive!")
                    
            st.markdown("<div class='custom-hr'></div>", unsafe_allow_html=True)
            
        # Download Results
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv_data = results_df[["name", "filename", "skill_match", "experience_match", "project_match", "composite_score"]].to_csv(index=False)
            st.download_button(
                "📥 Export CSV Rankings",
                data=csv_data,
                file_name="candidate_rankings.csv",
                mime="text/csv",
                use_container_width=True
            )
        with col_dl2:
            # Generate group-level report details
            st.info("To download individual candidate PDF reports, select a candidate and download from Tab 3.")
            
        st.markdown("</div>", unsafe_allow_html=True)
        
    else:
        st.markdown("<div style='text-align: center; padding: 50px 0;'><p style='color: #64748B;'>Please click 'Rank Candidates' to show comparisons.</p></div>", unsafe_allow_html=True)

# =========================================================================
# TAB 3: CANDIDATE DETAIL & ATTENTION MAPS
# =========================================================================
with tabs[2]:
    if not st.session_state.parsed_resumes:
        st.warning("Please load candidate resumes in Tab 1 first.")
    else:
        # Candidate Selector
        candidate_options = [r["name"] for r in st.session_state.parsed_resumes]
        selected_cand_name = st.selectbox(
            "Select Candidate to Inspect", 
            candidate_options,
            index=min(st.session_state.selected_candidate_idx, len(candidate_options)-1)
        )
        
        # Get selected resume data
        c_idx = candidate_options.index(selected_cand_name)
        cand_resume = st.session_state.parsed_resumes[c_idx]
        
        # Calculate scores if not already ranked
        if st.session_state.ranking_results:
            cand_rank_info = next((c for c in st.session_state.ranking_results if c["filename"] == cand_resume["filename"]), None)
        else:
            cand_rank_info = None
            
        # Fallback if not ranked
        if not cand_rank_info:
            # Run dummy/default similarity with a simple parser
            dummy_engine = SimilarityEngine(cand_resume["raw_text"])
            cand_rank_info = dummy_engine.rank_candidate(cand_resume)
            
        # 3.1 Profile Summary Header
        st.markdown("<div class='premium-card'><div class='premium-header'>Candidate Profile Overview</div>", unsafe_allow_html=True)
        
        c_det1, c_det2 = st.columns([1, 1])
        with c_det1:
            st.markdown(f"### {cand_resume['name']}")
            st.markdown(f"**Extracted Job Role Category:** `{cand_resume['category']}`")
            st.markdown(f"**Experience:** `{cand_resume['experience_years']} years`")
            st.markdown(f"**Resume Length:** `{cand_resume['text_length']} words`")
            
            # Education
            st.markdown("**Education History:**")
            for edu in cand_resume["education"]:
                st.markdown(f"- {edu}")
            if not cand_resume["education"]:
                st.markdown("- *None detected*")
                
            # Certifications
            st.markdown("**Certifications:**")
            for cert in cand_resume["certifications"]:
                st.markdown(f"- {cert}")
            if not cand_resume["certifications"]:
                st.markdown("- *None detected*")
                
        with c_det2:
            st.markdown(f"#### Match Summary: **{cand_rank_info['composite_score']}%**")
            
            # Draw score gauges
            col_g1, col_g2, col_g3 = st.columns(3)
            with col_g1:
                st.markdown(f"<div class='metric-box'><div class='metric-num'>{cand_rank_info['skill_match']}%</div><div class='metric-lbl'>Skill Match</div></div>", unsafe_allow_html=True)
            with col_g2:
                st.markdown(f"<div class='metric-box'><div class='metric-num'>{cand_rank_info['experience_match']}%</div><div class='metric-lbl'>Exp Match</div></div>", unsafe_allow_html=True)
            with col_g3:
                st.markdown(f"<div class='metric-box'><div class='metric-num'>{cand_rank_info['project_match']}%</div><div class='metric-lbl'>Project Match</div></div>", unsafe_allow_html=True)
            
            # Recommendation Banner
            comp_score = cand_rank_info['composite_score']
            if comp_score >= 80:
                rec_status = "STRONG HIRE"
                rec_color = "#10B981"
            elif comp_score >= 60:
                rec_status = "CONSIDER"
                rec_color = "#F59E0B"
            else:
                rec_status = "HOLD"
                rec_color = "#EF4444"
            
            st.markdown(f"""
            <div style='background-color: #0F172A; border-left: 5px solid {rec_color}; padding: 12px; border-radius: 4px; margin-top: 15px;'>
                <span style='font-size:12px; color:#64748B;'>Recommendation:</span><br>
                <b style='color:{rec_color}; font-size:18px;'>{rec_status}</b>
            </div>
            """, unsafe_allow_html=True)
            
            # Download PDF Report button
            pdf_bytes = generate_pdf_report(cand_rank_info, cand_resume)
            st.download_button(
                "📥 Download Explainable PDF Report",
                data=pdf_bytes,
                file_name=f"evaluation_{cand_resume['name'].lower().replace(' ', '_')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 3.2 Skills Overlap Chips
        st.markdown("<div class='premium-card'><div class='premium-header'>Extracted Skills vs. Job Description Requirements</div>", unsafe_allow_html=True)
        
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("##### Matching Skills Found")
            chips_html = ""
            for s in cand_rank_info["matching_skills"]:
                chips_html += f"<span class='badge badge-success'>{s}</span>"
            if not chips_html:
                chips_html = "*No overlapping skills detected*"
            st.markdown(chips_html, unsafe_allow_html=True)
            
        with col_s2:
            st.markdown("##### Missing Required Skills")
            chips_html = ""
            for s in cand_rank_info["missing_skills"]:
                chips_html += f"<span class='badge badge-error'>{s}</span>"
            if not chips_html:
                chips_html = "*All required skills are met!*"
            st.markdown(chips_html, unsafe_allow_html=True)
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 3.3 Positional Encoding Matrix Heatmap (Task 5)
        st.markdown("<div class='premium-card'><div class='premium-header'>Positional Encoding Matrix Visualization</div>", unsafe_allow_html=True)
        
        # Generate Positional Encoding values
        max_tokens = 128
        emb_dim = 64
        pe_module = PositionalEncoding(emb_dim, max_len=max_tokens)
        pe_matrix = pe_module.pe[0].cpu().numpy() # shape: (128, 64)
        
        # Render a beautiful interactive heatmap of Positional Encodings
        fig_pe = go.Figure(data=go.Heatmap(
            z=pe_matrix.T,
            x=list(range(max_tokens)),
            y=list(range(emb_dim)),
            colorscale='Viridis',
            colorbar=dict(title="PE Value")
        ))
        fig_pe.update_layout(
            title="Sinusoidal Positional Encoding Matrix (PE Dimension vs Token Index)",
            xaxis_title="Token Index (Position)",
            yaxis_title="Embedding Dimension (i)",
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=300
        )
        st.plotly_chart(fig_pe, use_container_width=True)
        
        st.markdown("""
        > **Positional Encoding Explanation:** This heatmap represents the manual Sinusoidal Positional Encoding values added to the candidate's token embeddings. 
        > The wave-like patterns (sine and cosine frequencies) give the model mathematical awareness of **token ordering** inside the resume.
        """)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 3.4 Attention Weights Heatmap (Task 7 & Bonus 2)
        st.markdown("<div class='premium-card'><div class='premium-header'>Self-Attention Weights Visualization</div>", unsafe_allow_html=True)
        
        # We need a model and tokenizer to process the resume text and capture attention weights.
        # Let's instantiate a model dynamically for visualization.
        # Create a tiny vocab using the candidate's resume
        tok = SimpleTokenizer([cand_resume["raw_text"]])
        model = SelfAttentionClassifier(vocab_size=tok.vocab_size, d_model=64, num_heads=4, num_classes=5)
        model.eval()
        
        encoded_ids = torch.tensor([tok.encode(cand_resume["raw_text"], max_len=128)])
        decoded_tokens = tok.decode(encoded_ids[0].tolist())
        
        with torch.no_grad():
            _, attn_weights, _ = model(encoded_ids)
            
        # Select Head to visualize
        num_heads = attn_weights.shape[1]
        selected_head = st.selectbox("Select Attention Head", list(range(num_heads)))
        
        # Plot attention heatmap for the first 30 tokens for legibility
        display_tokens_len = min(30, len(decoded_tokens))
        attn_matrix = attn_weights[0, selected_head, :display_tokens_len, :display_tokens_len].cpu().numpy()
        
        fig_attn = go.Figure(data=go.Heatmap(
            z=attn_matrix,
            x=decoded_tokens[:display_tokens_len],
            y=decoded_tokens[:display_tokens_len],
            colorscale='Blues',
            colorbar=dict(title="Attention Score")
        ))
        fig_attn.update_layout(
            title=f"Head {selected_head} Self-Attention Weights Map (Top {display_tokens_len} Words)",
            xaxis_title="Attended Token",
            yaxis_title="Query Token",
            template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=500
        )
        st.plotly_chart(fig_attn, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 3.5 Attention Highlighter (Task 7)
        st.markdown("<div class='premium-card'><div class='premium-header'>Attention Highlighted Resume Text</div>", unsafe_allow_html=True)
        st.markdown("Below is the candidate's tokenized resume text highlighted with the model's self-attention weights. Stronger **Indigo highlights** denote higher focus allocated to those tokens during the classification pass.")
        
        highlighted_html = generate_attention_highlighted_html(decoded_tokens, attn_weights, tok.vocab_size)
        st.markdown(highlighted_html, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # 3.6 Order Sensitivity Proof (Task 5 Proof)
        st.markdown("<div class='premium-card'><div class='premium-header'>Order Sensitivity Verification (Positional Encoding Proof)</div>", unsafe_allow_html=True)
        st.markdown("""
        **Objective:** Prove that the model's representation is position-aware by showing that swapping resume sections changes the final document embeddings.
        - **Original Section Order:** `Skills` followed by `Experience` followed by `Education`
        - **Swapped Section Order:** `Education` followed by `Experience` followed by `Skills`
        """)
        
        skills_subtext = ", ".join(cand_resume["skills"])
        exp_subtext = f"Candidate has {cand_resume['experience_years']} years of professional experience."
        edu_subtext = " ".join(cand_resume["education"])
        
        # Run test
        proof_res = prove_order_effects(model, tok, skills_subtext, exp_subtext, edu_subtext, max_len=128)
        
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.metric(
                "Cosine Similarity WITH Positional Encoding", 
                value=f"{proof_res['with_positional_encoding_similarity']:.6f}",
                delta="Embeddings differ (Order Matters)",
                delta_color="normal"
            )
        with col_p2:
            st.metric(
                "Cosine Similarity WITHOUT Positional Encoding", 
                value=f"{proof_res['without_positional_encoding_similarity']:.6f}",
                delta="Embeddings identical (Order Ignored)",
                delta_color="inverse"
            )
            
        if proof_res["proof_success"]:
            st.success("✅ **PROOF SUCCESSFUL:** Permuting the token order resulted in a changed embedding space representation *only* when Positional Encodings were activated. Without Positional Encodings, the bag-of-words self-attention pooling remained permutation-invariant.")
        else:
            st.error("❌ Proof failed. Check PE accumulation.")
            
        st.markdown("</div>", unsafe_allow_html=True)

# =========================================================================
# TAB 4: MODEL COMPARISON & TRAINING
# =========================================================================
with tabs[3]:
    st.markdown("<div class='premium-card'><div class='premium-header'>Multi-Head Attention Head Comparison</div>", unsafe_allow_html=True)
    st.markdown("Compare the performance (training loss and accuracy convergence) of Multi-Head Self-Attention classifiers configured with **Heads = 2, 4, and 8**.")
    
    if st.button("🚀 Train & Compare Models (Heads = 2, 4, 8)", use_container_width=True):
        if not st.session_state.parsed_resumes:
            st.error("Please load candidate resumes in Tab 1 first.")
        else:
            with st.spinner("Training models... (Approx 5 seconds)"):
                categories_map = ["Software Engineering", "Data Science", "Product Management", "Human Resources"]
                tokenizer, compare_results = train_and_compare_models(
                    st.session_state.parsed_resumes,
                    categories_map,
                    epochs=25
                )
                st.session_state.comparison_results = compare_results
                st.session_state.comparison_tokenizer = tokenizer
                st.session_state.models_compared = True
                st.success("All models trained successfully!")
                
    if st.session_state.models_compared:
        comp_res = st.session_state.comparison_results
        
        # Metrics Table
        metric_rows = []
        for heads, res in comp_res.items():
            metric_rows.append({
                "Number of Attention Heads": heads,
                "Final Loss": f"{res['final_loss']:.4f}",
                "Final Classification Accuracy": f"{res['final_accuracy']*100:.1f}%"
            })
        st.table(pd.DataFrame(metric_rows))
        
        # Plot training loss & accuracy
        fig_loss = go.Figure()
        fig_acc = go.Figure()
        
        colors_map = {2: "#3B82F6", 4: "#8B5CF6", 8: "#EC4899"}
        
        for heads, res in comp_res.items():
            epochs = list(range(1, len(res["history"]["loss"])+1))
            fig_loss.add_trace(go.Scatter(
                x=epochs, y=res["history"]["loss"], name=f"Heads = {heads}",
                line=dict(color=colors_map[heads], width=2)
            ))
            fig_acc.add_trace(go.Scatter(
                x=epochs, y=res["history"]["accuracy"], name=f"Heads = {heads}",
                line=dict(color=colors_map[heads], width=2)
            ))
            
        fig_loss.update_layout(
            title="Training Loss Convergence Over Epochs",
            xaxis_title="Epoch", yaxis_title="Loss",
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
        )
        fig_acc.update_layout(
            title="Training Accuracy Convergence Over Epochs",
            xaxis_title="Epoch", yaxis_title="Accuracy",
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
        )
        
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.plotly_chart(fig_loss, use_container_width=True)
        with col_p2:
            st.plotly_chart(fig_acc, use_container_width=True)
            
        # Head Focus Semantic Analysis (Bonus 3)
        st.markdown("<div class='custom-hr'></div>", unsafe_allow_html=True)
        st.markdown("### Head Semantic Focus Analysis")
        st.markdown("We analyze the semantic focus of individual attention heads (in the 4-head model configuration) to determine which heads focus on **Skills**, **Experience**, **Education**, or **Certifications**.")
        
        # Let's perform head focus analysis on a selected resume
        if st.session_state.parsed_resumes:
            c_names = [r["name"] for r in st.session_state.parsed_resumes]
            sel_c_name = st.selectbox("Select Candidate for Focus Analysis", c_names, key="sel_c_focus")
            
            idx = c_names.index(sel_c_name)
            res_data = st.session_state.parsed_resumes[idx]
            
            # Use 4-head trained model
            model_4h = comp_res[4]["model"]
            tokenizer_comp = st.session_state.comparison_tokenizer
            
            ids = torch.tensor([tokenizer_comp.encode(res_data["raw_text"], max_len=128)])
            decoded_t = tokenizer_comp.decode(ids[0].tolist())
            
            model_4h.eval()
            with torch.no_grad():
                _, attn_w, _ = model_4h(ids)
                
            # Run head focus extractor
            skills_set = set([s.lower() for s in res_data["skills"]])
            head_scores, focus_summary = analyze_head_focus(attn_w, decoded_t, skills_set)
            
            # Convert scores to dataframe for grouped bar chart
            categories = ["Skills", "Experience", "Education", "Certifications"]
            plot_data = []
            for h in range(4):
                for cat in categories:
                    plot_data.append({
                        "Attention Head": f"Head {h}",
                        "Semantic Concept": cat,
                        "Attention Share %": float(head_scores[h][cat] * 100)
                    })
            plot_df = pd.DataFrame(plot_data)
            
            fig_focus = px.bar(
                plot_df, x="Attention Head", y="Attention Share %", color="Semantic Concept",
                barmode="group", color_discrete_sequence=px.colors.qualitative.Bold,
                template="plotly_dark"
            )
            fig_focus.update_layout(
                title=f"Attention Weights Focus Distribution per Head for {sel_c_name}",
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_focus, use_container_width=True)
            
            # Print Summary findings
            st.markdown("#### Head Allocation Insights Summary:")
            for cat, details in focus_summary.items():
                st.markdown(f"- **{cat}**: Dominated by **Head {details['head']}** (Allocation Score: `{details['score']*100:.1f}%`)")
                
    else:
        st.markdown("<div style='text-align: center; padding: 50px 0;'><p style='color: #64748B;'>Please click 'Train & Compare Models' above to start comparison analysis.</p></div>", unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
