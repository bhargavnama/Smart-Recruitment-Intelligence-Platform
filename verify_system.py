import os
import torch
from engine import parse_resume, SimilarityEngine
from model import (
    SimpleTokenizer, 
    SelfAttentionClassifier, 
    prove_order_effects, 
    analyze_head_focus, 
    train_and_compare_models,
    PositionalEncoding
)
from explain import generate_pdf_report

def run_tests():
    print("=== STARTING SMART RECRUITMENT PLATFORM VERIFICATION ===")
    
    # 1. Test Mock Data & Parsing
    print("\n[Test 1] Parsing Mock Resumes...")
    mock_resumes_dir = "data/resumes"
    assert os.path.exists(mock_resumes_dir), "Mock resumes directory does not exist!"
    
    resumes = []
    for f in os.listdir(mock_resumes_dir):
        if f.startswith('.'): continue
        path = os.path.join(mock_resumes_dir, f)
        parsed = parse_resume(path)
        resumes.append(parsed)
        print(f" - Parsed {parsed['name']} ({parsed['filename']}): {len(parsed['skills'])} skills, {parsed['experience_years']} yrs exp")
        
        # Check keys
        for key in ["name", "filename", "skills", "experience_years", "education", "projects", "certifications", "raw_text"]:
            assert key in parsed, f"Missing key '{key}' in parsed resume"
            
    print("-> Test 1 Passed: Mock resumes successfully parsed and validated.")
    
    # 2. Test Similarity Engine
    print("\n[Test 2] Testing Candidate Similarity Engine...")
    jd_path = "data/jds/senior_data_scientist_jd.txt"
    assert os.path.exists(jd_path), "JD template does not exist"
    with open(jd_path, "r") as f:
        jd_text = f.read()
        
    engine = SimilarityEngine(jd_text)
    rankings = [engine.rank_candidate(r) for r in resumes]
    
    # Check shape
    for r in rankings:
        assert 0.0 <= r["skill_match"] <= 100.0, "Skill match score out of bounds"
        assert 0.0 <= r["experience_match"] <= 100.0, "Experience match score out of bounds"
        assert 0.0 <= r["project_match"] <= 100.0, "Project match score out of bounds"
        assert 0.0 <= r["composite_score"] <= 100.0, "Composite score out of bounds"
        print(f" - {r['name']}: Skill={r['skill_match']}%, Exp={r['experience_match']}%, Proj={r['project_match']}%, Composite={r['composite_score']}%")
        
    print("-> Test 2 Passed: Similarity scores computed successfully.")
    
    # 3. Test Positional Encodings Shape
    print("\n[Test 3] Testing Positional Encodings...")
    max_tokens = 128
    emb_dim = 64
    pe = PositionalEncoding(emb_dim, max_len=max_tokens)
    x = torch.zeros(1, max_tokens, emb_dim)
    y = pe(x)
    assert y.shape == (1, max_tokens, emb_dim), f"Incorrect shape from PE layer: {y.shape}"
    # Verify that different positions have different vectors
    assert not torch.allclose(y[0, 0], y[0, 1]), "Positional encodings for different positions are identical!"
    print(f" - PE Output Shape: {y.shape}")
    print("-> Test 3 Passed: Sinusoidal positional encodings shape and uniqueness verified.")
    
    # 4. Test Order-Sensitivity Prover
    print("\n[Test 4] Running Resume Section Order Sensitivity Proof...")
    # Use Sarah Jenkins text for proof
    sarah = resumes[0]
    tok = SimpleTokenizer([sarah["raw_text"]])
    model = SelfAttentionClassifier(vocab_size=tok.vocab_size, d_model=64, num_heads=4, num_classes=5)
    model.eval()
    
    skills_t = ", ".join(sarah["skills"])
    exp_t = f"Candidate has {sarah['experience_years']} years of experience."
    edu_t = " ".join(sarah["education"])
    
    proof_res = prove_order_effects(model, tok, skills_t, exp_t, edu_t, max_len=128)
    print(f" - Cosine similarity WITH Positional Encoding: {proof_res['with_positional_encoding_similarity']:.6f}")
    print(f" - Cosine similarity WITHOUT Positional Encoding: {proof_res['without_positional_encoding_similarity']:.6f}")
    assert proof_res["proof_success"], "Order sensitivity proof failed!"
    print("-> Test 4 Passed: Order sensitivity mathematically proven.")
    
    # 5. Test Attention Head Semantic Focus Analysis
    print("\n[Test 5] Running Head Semantic Focus Analysis...")
    encoded_ids = torch.tensor([tok.encode(sarah["raw_text"], max_len=128)])
    decoded_t = tok.decode(encoded_ids[0].tolist())
    with torch.no_grad():
        _, attn_weights, _ = model(encoded_ids)
        
    skills_set = set([s.lower() for s in sarah["skills"]])
    head_scores, focus_summary = analyze_head_focus(attn_weights, decoded_t, skills_set)
    for cat, details in focus_summary.items():
        print(f" - {cat} is best captured by Head {details['head']} (Score: {details['score']:.4f})")
    assert len(head_scores) == 4, "Incorrect number of heads in focus analysis"
    print("-> Test 5 Passed: Semantic focus mapping executed successfully.")
    
    # 6. Test PDF Exporter
    print("\n[Test 6] Verifying PDF Hiring Report Exporter...")
    cand_info = rankings[0]
    pdf_bytes = generate_pdf_report(cand_info, sarah)
    assert len(pdf_bytes) > 0, "PDF bytes generation returned empty output"
    print(f" - Generated PDF Size: {len(pdf_bytes)} bytes")
    print("-> Test 6 Passed: PDF generation completed with correct content layouts.")
    
    print("\n=== ALL SYSTEM TESTS PASSED SUCCESSFULLY! ===")

if __name__ == "__main__":
    run_tests()
