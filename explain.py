import os
import io
import html
import re
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor

def generate_pdf_report(candidate_rank_info, parsed_resume):
    """
    Generates a beautiful, professional PDF Evaluation Report for a candidate
    using reportlab and returns the bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, 
        pagesize=letter, 
        rightMargin=40, 
        leftMargin=40, 
        topMargin=40, 
        bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Theme colors (Indigo & Slate)
    primary = HexColor('#4F46E5')    # Indigo
    secondary = HexColor('#1F2937')  # Slate
    neutral_bg = HexColor('#F3F4F6') # Light Grey
    border_color = HexColor('#E5E7EB')
    
    # Custom styles
    title_style = ParagraphStyle(
        'RepTitle', parent=styles['Heading1'], fontSize=20, leading=24, textColor=primary, spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        'RepSubTitle', parent=styles['Normal'], fontSize=11, leading=14, textColor=HexColor('#4B5563'), spaceAfter=15
    )
    section_style = ParagraphStyle(
        'RepSec', parent=styles['Heading2'], fontSize=13, leading=16, textColor=secondary, spaceBefore=12, spaceAfter=6, keepWithNext=True
    )
    body_style = ParagraphStyle(
        'RepBody', parent=styles['Normal'], fontSize=9.5, leading=13, textColor=HexColor('#374151'), spaceAfter=4
    )
    bullet_style = ParagraphStyle(
        'RepBullet', parent=styles['Normal'], fontSize=9.5, leading=13, textColor=HexColor('#374151'), leftIndent=12, firstLineIndent=-8, spaceAfter=3
    )
    
    story = []
    
    # Title Block
    story.append(Paragraph("CANDIDATE EVALUATION REPORT", title_style))
    story.append(Paragraph(f"Candidate: <b>{candidate_rank_info['name']}</b> | File: {candidate_rank_info['filename']}", subtitle_style))
    
    # Score Table
    score_data = [
        [
            Paragraph("<b>Evaluation Metric</b>", body_style), 
            Paragraph("<b>Score %</b>", body_style), 
            Paragraph("<b>Weight</b>", body_style),
            Paragraph("<b>Weighted Score</b>", body_style)
        ],
        [Paragraph("Skill Match", body_style), f"{candidate_rank_info['skill_match']}%", "50%", f"{round(candidate_rank_info['skill_match']*0.5, 1)}%"],
        [Paragraph("Experience Match", body_style), f"{candidate_rank_info['experience_match']}%", "30%", f"{round(candidate_rank_info['experience_match']*0.3, 1)}%"],
        [Paragraph("Project & Semantic Match", body_style), f"{candidate_rank_info['project_match']}%", "20%", f"{round(candidate_rank_info['project_match']*0.2, 1)}%"],
        [
            Paragraph("<b>COMPOSITE MATCH SCORE</b>", body_style), 
            Paragraph(f"<b>{candidate_rank_info['composite_score']}%</b>", body_style),
            "100%",
            Paragraph(f"<b>{candidate_rank_info['composite_score']}%</b>", body_style)
        ]
    ]
    
    score_table = Table(score_data, colWidths=[180, 100, 100, 120])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (3, 0), primary),
        ('TEXTCOLOR', (0, 0), (3, 0), HexColor('#FFFFFF')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BACKGROUND', (0, 1), (-1, -2), neutral_bg),
        ('BACKGROUND', (0, -1), (-1, -1), HexColor('#EEF2F6')),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    
    # Quick fix for text colors inside table headers
    for i in range(4):
        score_data[0][i].style.textColor = HexColor('#FFFFFF')
        
    story.append(score_table)
    story.append(Spacer(1, 15))
    
    # Recommendation Section
    comp_score = candidate_rank_info['composite_score']
    if comp_score >= 80:
        rec_status = "STRONG HIRE"
        rec_color = "#10B981" # Green
        rec_desc = "The candidate is an exceptionally strong fit. Their skills, projects, and experience closely align with the core requirements of the Job Description."
    elif comp_score >= 60:
        rec_status = "CONSIDER / INTERVIEW"
        rec_color = "#F59E0B" # Amber
        rec_desc = "The candidate shows good potential and overlaps well in key skill areas. Recommend moving forward to a technical interview round."
    else:
        rec_status = "HOLD / REJECT"
        rec_color = "#EF4444" # Red
        rec_desc = "The candidate does not meet sufficient matching criteria. There are significant gaps in core skills and/or experience required."
        
    rec_html = f"<font color='{rec_color}'><b>{rec_status}</b></font>"
    
    rec_data = [
        [Paragraph(f"<b>Recommendation:</b> {rec_html}", body_style)],
        [Paragraph(rec_desc, body_style)]
    ]
    rec_table = Table(rec_data, colWidths=[500])
    rec_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), HexColor('#F9FAFB')),
        ('BOX', (0, 0), (-1, -1), 1, HexColor(rec_color)),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    
    story.append(rec_table)
    story.append(Spacer(1, 15))
    
    # Extracted Info
    story.append(Paragraph("Candidate Profile Highlights", section_style))
    story.append(Paragraph(f"<b>Estimated Experience:</b> {parsed_resume['experience_years']} years", body_style))
    
    # Education
    story.append(Paragraph("<b>Education:</b>", body_style))
    if parsed_resume['education']:
        for edu in parsed_resume['education']:
            story.append(Paragraph(f"• {edu}", bullet_style))
    else:
        story.append(Paragraph("• Not explicitly extracted", bullet_style))
        
    # Certifications
    story.append(Paragraph("<b>Certifications:</b>", body_style))
    if parsed_resume['certifications']:
        for cert in parsed_resume['certifications']:
            story.append(Paragraph(f"• {cert}", bullet_style))
    else:
        story.append(Paragraph("• None detected", bullet_style))
        
    story.append(Spacer(1, 10))
    
    # Skills Matching Details
    story.append(Paragraph("Skills Overlap Analysis", section_style))
    
    matching_str = ", ".join(candidate_rank_info['matching_skills']) if candidate_rank_info['matching_skills'] else "None"
    missing_str = ", ".join(candidate_rank_info['missing_skills']) if candidate_rank_info['missing_skills'] else "None"
    
    story.append(Paragraph(f"<b>Matching Skills Found:</b> {matching_str}", body_style))
    story.append(Paragraph(f"<b>Missing/Unmatched Skills Required:</b> <font color='red'>{missing_str}</font>", body_style))
    
    story.append(Spacer(1, 12))
    
    # Evidence Snippets
    story.append(Paragraph("Key Matching Evidence", section_style))
    evidence = find_evidence_snippets(parsed_resume["raw_text"], candidate_rank_info["matching_skills"])
    if evidence:
        for idx, ev in enumerate(evidence[:4]):
            story.append(Paragraph(f"{idx+1}. \"...{ev}...\"", bullet_style))
    else:
        story.append(Paragraph("No direct matching sentence snippets extracted, semantic overlap matches found in project history.", body_style))
        
    # Build Document
    doc.build(story)
    
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes

def find_evidence_snippets(resume_text, matching_skills):
    """
    Searches the resume text for sentences containing matching skills
    to serve as explainability evidence.
    """
    sentences = re.split(r'(?<=[.!?])\s+', resume_text)
    evidence = []
    
    # Normalize skills for lookup
    skills_lower = {s.lower() for s in matching_skills}
    
    for sentence in sentences:
        sentence_clean = sentence.strip().replace('\n', ' ')
        if len(sentence_clean) < 15:
            continue
            
        # Count overlaps
        words = set(re.findall(r'\b\w+\b', sentence_clean.lower()))
        overlaps = words.intersection(skills_lower)
        
        # Also check multi-word overlaps
        for skill in matching_skills:
            if " " in skill and skill.lower() in sentence_clean.lower():
                overlaps.add(skill.lower())
                
        if overlaps:
            evidence.append((len(overlaps), sentence_clean))
            
    # Sort by number of overlaps (highest first)
    evidence.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in evidence]

def generate_attention_highlighted_html(decoded_tokens, attn_weights, vocab_size):
    """
    Renders the tokens as an HTML block where background color opacity is
    proportional to the self-attention weights.
    attn_weights shape: (1, num_heads, seq_len, seq_len)
    """
    # Average attention directed to each token across all heads and all context queries
    # avg_attn shape: (seq_len,)
    avg_attn = attn_weights[0].mean(dim=0).mean(dim=0).cpu().detach().numpy()
    
    # Normalize attention weights for high-contrast highlighting
    max_weight = np.max(avg_attn) if np.max(avg_attn) > 0 else 1.0
    min_weight = np.min(avg_attn)
    denom = (max_weight - min_weight) if (max_weight - min_weight) > 0 else 1.0
    normalized_attn = (avg_attn - min_weight) / denom
    
    html_output = ["<div style='background-color: #1E293B; color: #F8FAFC; padding: 15px; border-radius: 8px; font-family: monospace; font-size: 13px; line-height: 1.8; border: 1px solid #334155; word-wrap: break-word; overflow-y: auto; max-height: 400px;'>"]
    
    # Skip pad and unknown tokens if possible, or show them with zero styling
    for idx, token in enumerate(decoded_tokens):
        if idx >= len(normalized_attn):
            break
            
        weight = normalized_attn[idx]
        raw_attn = avg_attn[idx]
        
        # HTML escape token
        escaped_token = html.escape(token)
        
        # Color mapping (Indigo tint: rgba(99, 102, 241, opacity))
        # Use opacity scale between 0.05 and 0.85
        opacity = 0.05 + (weight * 0.80)
        
        # Set text color: light text for high opacity, slightly dimmer for low opacity
        text_color = "#FFFFFF" if weight > 0.4 else "#94A3B8"
        font_weight = "bold" if weight > 0.6 else "normal"
        
        span = f"<span title='Attn Weight: {raw_attn:.4f}' style='background-color: rgba(99, 102, 241, {opacity:.3f}); color: {text_color}; font-weight: {font_weight}; padding: 2px 4px; margin: 1px; border-radius: 3px; display: inline-block;'>{escaped_token}</span>"
        html_output.append(span)
        
    html_output.append("</div>")
    return "".join(html_output)
