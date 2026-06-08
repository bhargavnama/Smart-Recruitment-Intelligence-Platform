import os
import re
import pypdf
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Comprehensive skills dictionary categorized by domain
SKILLS_DB = {
    # Data Science & Machine Learning
    "python", "pytorch", "tensorflow", "keras", "scikit-learn", "sklearn", "pandas", "numpy", 
    "scipy", "nlp", "natural language processing", "computer vision", "opencv", "transformers", 
    "llms", "deep learning", "machine learning", "neural networks", "xgboost", "lightgbm", 
    "r", "statistics", "data visualization", "matplotlib", "seaborn", "plotly", "tableau", 
    "powerbi", "analytics", "snowflake", "spark", "hadoop", "sql", "nosql",
    
    # Frontend Development
    "react", "angular", "vue", "javascript", "typescript", "html5", "css3", "sass", "less", 
    "tailwind", "bootstrap", "redux", "next.js", "nuxt", "gatsby", "webpack", "babel", 
    "jest", "cypress", "npm", "yarn", "vite", "frontend",
    
    # Backend Development
    "node.js", "nodejs", "express", "django", "flask", "fastapi", "spring boot", "java", 
    "go", "golang", "c#", "c++", "ruby", "rails", "php", "laravel", "graphql", "rest apis", 
    "microservices", "redis", "mongodb", "postgresql", "mysql", "sqlite", "backend",
    
    # DevOps & Cloud
    "aws", "amazon web services", "azure", "gcp", "google cloud", "docker", "kubernetes", 
    "jenkins", "terraform", "ansible", "ci/cd", "github actions", "gitlab", "linux", 
    "bash", "shell", "nginx", "apache", "prometheus", "grafana", "cloud computing",
    
    # Management & HR
    "agile", "scrum", "jira", "confluence", "product strategy", "product roadmap", 
    "user research", "market analysis", "talent acquisition", "technical recruiting", 
    "recruitment", "ats", "workday", "onboarding", "conflict resolution", "hr policies", 
    "performance management", "linkedin recruiter", "project management", "budgeting", 
    "leadership", "communication", "teamwork", "problem solving"
}

CERTIFICATIONS_KEYWORDS = [
    "aws", "azure", "gcp", "pmp", "scrum", "shrm", "cissp", "ceh", "ccna", "comptia", 
    "nvidia", "certified", "specialty", "associate", "professional"
]

DEGREE_PATTERNS = [
    r"\bB\.?S\b", r"\bM\.?S\b", r"\bPh\.?D\b", r"\bB\.?Tech\b", r"\bM\.?Tech\b", 
    r"\bM\.?B\.?A\b", r"\bB\.?A\b", r"\bM\.?A\b", r"\bBachelor(?:'s)?\b", r"\bMaster(?:'s)?\b", 
    r"\bDoctor(?:ate)?\b", r"\bPhD\b"
]

def extract_text_from_pdf(pdf_path):
    """Extracts raw text from a PDF file using pypdf."""
    try:
        reader = pypdf.PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        print(f"Error parsing PDF {pdf_path}: {e}")
        return ""

def extract_text_from_file(file_path):
    """Extracts text based on file extension."""
    _, ext = os.path.splitext(file_path.lower())
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    else:
        # Fallback to reading as plain text
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception as e:
            print(f"Error parsing text file {file_path}: {e}")
            return ""

def clean_text(text):
    """Cleans text for processing and keyword extraction."""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_skills(text):
    """Extracts skills from text based on our skills database."""
    cleaned = clean_text(text)
    extracted = []
    # Match multi-word skills first (like 'machine learning', 'natural language processing')
    sorted_skills = sorted(list(SKILLS_DB), key=len, reverse=True)
    
    # We will search using word boundaries for single words, or simple sub-string for multi-word
    for skill in sorted_skills:
        if " " in skill:
            if skill in cleaned:
                extracted.append(skill)
                # Remove matched multi-word skill to avoid sub-word overlap
                cleaned = cleaned.replace(skill, "")
        else:
            # Word boundary search for single words
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, cleaned):
                extracted.append(skill)
    
    # Capitalize skills beautifully for display
    display_mapping = {s: s.upper() if len(s) <= 4 else s.title() for s in extracted}
    # Fix specific capitalizations
    special_cases = {
        "pytorch": "PyTorch", "tensorflow": "TensorFlow", "scikit-learn": "Scikit-Learn", 
        "sklearn": "scikit-learn", "numpy": "NumPy", "nlp": "NLP", "llms": "LLMs", 
        "fastapi": "FastAPI", "node.js": "Node.js", "nodejs": "Node.js", "mongodb": "MongoDB", 
        "postgresql": "PostgreSQL", "mysql": "MySQL", "sqlite": "SQLite", "aws": "AWS", 
        "gcp": "GCP", "ci/cd": "CI/CD", "html5": "HTML5", "css3": "CSS3", "ats": "ATS", 
        "hr": "HR", "powerbi": "Power BI"
    }
    for k, v in special_cases.items():
        if k in display_mapping:
            display_mapping[k] = v
            
    return sorted(list(set(display_mapping.values())))

def extract_experience_years(text):
    """Estimates the total years of experience using regex pattern matching."""
    cleaned = clean_text(text)
    # Search for patterns like '5 years of experience', '8+ years', 'experience: 6 yrs'
    patterns = [
        r'(\d+)\+?\s*years?\s+(?:of\s+)?experience\b',
        r'experience[:\s\-]+(\d+)\+?\s*yrs?\b',
        r'(\d+)\+?\s*yrs?\s+(?:of\s+)?experience\b',
        r'total\s+experience[:\s\-]+(\d+)\+?\s*years?\b',
        r'(\d+)\+?\s*years?\s+in\b'
    ]
    
    years = []
    for pattern in patterns:
        matches = re.findall(pattern, cleaned)
        for m in matches:
            try:
                years.append(int(m))
            except ValueError:
                pass
                
    if years:
        return max(years)
        
    # Alternative: look for year ranges (e.g., 2018 - 2022, 2015-Present) and calculate
    year_ranges = re.findall(r'\b(20\d{2})\s*[-–—]\s*(20\d{2}|present|current)\b', cleaned)
    calculated_years = 0
    import datetime
    current_year = datetime.datetime.now().year
    
    for start, end in year_ranges:
        try:
            start_yr = int(start)
            end_yr = current_year if end in ['present', 'current'] else int(end)
            diff = end_yr - start_yr
            if 0 < diff < 20: # Sanity check
                calculated_years += diff
        except ValueError:
            pass
            
    if calculated_years > 0:
        return calculated_years
        
    # Default fallback: check if they have words like "Senior" -> 5 years, "Lead" -> 7 years, "Junior" -> 1 year
    if "senior" in cleaned or "lead" in cleaned or "principal" in cleaned:
        return 5
    elif "junior" in cleaned or "associate" in cleaned:
        return 1
    elif "intern" in cleaned:
        return 0
        
    return 2 # general default

def extract_education(text):
    """Extracts education milestones (degrees and institutes) from text."""
    lines = text.split('\n')
    extracted_edu = []
    
    for line in lines:
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
            
        # Check if line contains degree patterns
        has_degree = False
        for pattern in DEGREE_PATTERNS:
            if re.search(pattern, cleaned_line, re.IGNORECASE):
                has_degree = True
                break
                
        if has_degree:
            # Clean up double spaces, etc.
            cleaned_line = re.sub(r'\s+', ' ', cleaned_line)
            if len(cleaned_line) < 100: # Ensure it is a heading/bullet and not a paragraph
                extracted_edu.append(cleaned_line)
                
    if not extracted_edu:
        # Fallback: simple search in text block
        # Match lines near "education"
        idx = text.lower().find("education")
        if idx != -1:
            edu_block = text[idx:idx+300]
            for line in edu_block.split('\n')[1:4]:
                if len(line.strip()) > 5:
                    extracted_edu.append(line.strip())
                    
    return extracted_edu[:3] # return top 3 education items

def extract_projects(text):
    """Extracts projects and descriptions by splitting text or finding project headers."""
    # Look for a project section and extract sub-bullets or paragraphs
    lines = text.split('\n')
    projects = []
    in_projects_section = False
    project_buffer = []
    
    project_headers = ["projects", "personal projects", "academic projects", "key projects", "professional experience", "experience"]
    
    for line in lines:
        cleaned = line.strip()
        if not cleaned:
            continue
            
        # Detect section header
        if any(h == cleaned.lower().rstrip(':') for h in project_headers) or (len(cleaned) < 30 and "project" in cleaned.lower()):
            in_projects_section = True
            if project_buffer:
                projects.append(" ".join(project_buffer))
                project_buffer = []
            continue
            
        # If in project section and we hit another major section header, stop
        major_headers = ["skills", "education", "certifications", "summary", "languages", "interests", "contact"]
        if in_projects_section and any(cleaned.lower().startswith(mh) for mh in major_headers):
            in_projects_section = False
            if project_buffer:
                projects.append(" ".join(project_buffer))
                project_buffer = []
            break
            
        if in_projects_section:
            if cleaned.startswith(('-', '•', '*', '1.', '2.', '3.')):
                if project_buffer:
                    projects.append(" ".join(project_buffer))
                    project_buffer = []
                project_buffer.append(cleaned.lstrip('-•*1234567890. '))
            else:
                project_buffer.append(cleaned)
                
    if project_buffer:
        projects.append(" ".join(project_buffer))
        
    # Filter and clean projects
    cleaned_projects = [p for p in projects if len(p) > 20]
    if not cleaned_projects:
        # Fallback: slice sentences that look like achievements/projects
        sentences = re.split(r'\.\s+', text)
        cleaned_projects = [s.strip() for s in sentences if any(kw in s.lower() for kw in ["developed", "implemented", "designed", "architected", "built", "led"])][:4]
        
    return cleaned_projects[:4] # Top 4 projects

def extract_certifications(text):
    """Extracts certifications by looking for common certification keywords."""
    lines = text.split('\n')
    certs = []
    
    for line in lines:
        cleaned_line = line.strip()
        if not cleaned_line:
            continue
            
        # If line contains certification keywords and is not too long
        if any(kw in cleaned_line.lower() for kw in CERTIFICATIONS_KEYWORDS) and len(cleaned_line) < 80:
            # Avoid matching standard experience items
            if not any(ek in cleaned_line.lower() for ek in ["experience", "engineer", "developer", "manager"]):
                certs.append(cleaned_line.lstrip('-•*1234567890. '))
                
    # Fallback to keyword matching if none found
    if not certs:
        # Search for certifications in the text
        regex = r'\b(?:certified|certification|specialty|associate|pmp|cissp|scrum)\b'
        matches = re.finditer(regex, text, re.IGNORECASE)
        for m in matches:
            start = max(0, m.start() - 20)
            end = min(len(text), m.end() + 40)
            snippet = text[start:end].replace('\n', ' ').strip()
            certs.append(snippet)
            
    # Remove duplicates and clean
    cleaned_certs = []
    for c in certs:
        c_clean = re.sub(r'\s+', ' ', c).strip()
        if c_clean and len(c_clean) > 4 and c_clean not in cleaned_certs:
            cleaned_certs.append(c_clean)
            
    return cleaned_certs[:5]

def extract_category(text):
    """Detects resume category based on keywords or explicit Category label."""
    cleaned = text.lower()
    
    # Check for explicit label first
    match = re.search(r'category\s*:\s*([^\n|]+)', text, re.IGNORECASE)
    if match:
        cat = match.group(1).strip().title()
        # Clean up separators if any
        cat = re.split(r'[|,\-\n]', cat)[0].strip()
        # Map to standard category name if substring match exists
        for std in ["Data Science", "Software Engineering", "Product Management", "Human Resources"]:
            if std.lower() in cat.lower():
                return std
        return cat
        
    # Fallback to keyword heuristics
    if any(k in cleaned for k in ["data scientist", "machine learning", "deep learning", "nlp", "computer vision", "statistics"]):
        return "Data Science"
    elif any(k in cleaned for k in ["software engineer", "frontend developer", "backend engineer", "full stack", "react", "typescript"]):
        return "Software Engineering"
    elif any(k in cleaned for k in ["product manager", "product owner", "product strategy", "roadmap"]):
        return "Product Management"
    elif any(k in cleaned for k in ["recruiter", "talent acquisition", "hr generalist", "human resource", "onboarding"]):
        return "Human Resources"
        
    return "Software Engineering" # general fallback

def parse_resume(file_path):
    """Full Information Extraction on a Resume file."""
    raw_text = extract_text_from_file(file_path)
    filename = os.path.basename(file_path)
    
    skills = extract_skills(raw_text)
    experience = extract_experience_years(raw_text)
    education = extract_education(raw_text)
    projects = extract_projects(raw_text)
    certifications = extract_certifications(raw_text)
    category = extract_category(raw_text)
    
    # Estimate candidate name from filename or first line
    name = os.path.splitext(filename)[0].replace("_resume", "").replace("_", " ").title()
    lines = [l.strip() for l in raw_text.split('\n') if l.strip()]
    if lines and len(lines[0]) < 30 and not any(kw in lines[0].lower() for kw in ["resume", "curriculum", "cv", "page"]):
        name = lines[0]
        
    return {
        "filename": filename,
        "name": name,
        "raw_text": raw_text,
        "category": category,
        "skills": skills,
        "experience_years": experience,
        "education": education,
        "projects": projects,
        "certifications": certifications,
        "text_length": len(raw_text.split())
    }

class SimilarityEngine:
    def __init__(self, jd_text):
        self.jd_text = jd_text
        self.jd_skills = set(extract_skills(jd_text))
        self.jd_experience = extract_experience_years(jd_text)
        
        # Build TF-IDF vectorizer for semantic matching
        self.vectorizer = TfidfVectorizer(stop_words='english')
        # Fit vectorizer on JD to capture relevant vocabulary
        self.vectorizer.fit([jd_text])
        self.jd_vector = self.vectorizer.transform([jd_text])

    def calculate_skill_match(self, resume_skills):
        """Calculates direct overlap percentage of skills."""
        if not self.jd_skills:
            return 100.0
            
        resume_skills_lower = {s.lower() for s in resume_skills}
        jd_skills_lower = {s.lower() for s in self.jd_skills}
        
        intersection = resume_skills_lower.intersection(jd_skills_lower)
        match_pct = (len(intersection) / len(jd_skills_lower)) * 100.0
        return min(match_pct, 100.0)

    def calculate_experience_match(self, resume_exp):
        """Calculates experience match score against JD requirements."""
        if self.jd_experience <= 0:
            return 100.0
            
        match_pct = (resume_exp / self.jd_experience) * 100.0
        # Give full credit if experience exceeds requirement, cap at 100%
        return min(match_pct, 100.0)

    def calculate_project_match(self, resume_projects, resume_text):
        """Calculates semantic similarity between resume project descriptions/text and JD."""
        if not resume_projects:
            # Fallback to whole resume text similarity
            combined_project_text = resume_text
        else:
            combined_project_text = " ".join(resume_projects)
            
        if not combined_project_text.strip():
            return 0.0
            
        try:
            resume_vector = self.vectorizer.transform([combined_project_text])
            sim = cosine_similarity(self.jd_vector, resume_vector)[0][0]
            # Scale cosine similarity (0 to 1) to percentage (0 to 100)
            return float(sim * 100.0)
        except Exception as e:
            print(f"Error computing project match: {e}")
            return 0.0

    def rank_candidate(self, parsed_resume):
        """Computes matches and aggregate composite score for a parsed resume."""
        skill_pct = self.calculate_skill_match(parsed_resume["skills"])
        exp_pct = self.calculate_experience_match(parsed_resume["experience_years"])
        proj_pct = self.calculate_project_match(parsed_resume["projects"], parsed_resume["raw_text"])
        
        # Composite Weighting: 50% Skills, 30% Experience, 20% Projects & Semantics
        composite_score = (skill_pct * 0.50) + (exp_pct * 0.30) + (proj_pct * 0.20)
        
        # Highlight skills matching and missing
        resume_skills_lower = {s.lower() for s in parsed_resume["skills"]}
        matching_skills = []
        missing_skills = []
        
        for js in self.jd_skills:
            if js.lower() in resume_skills_lower:
                matching_skills.append(js)
            else:
                missing_skills.append(js)
                
        return {
            "name": parsed_resume["name"],
            "filename": parsed_resume["filename"],
            "skill_match": round(skill_pct, 1),
            "experience_match": round(exp_pct, 1),
            "project_match": round(proj_pct, 1),
            "composite_score": round(composite_score, 1),
            "matching_skills": sorted(matching_skills),
            "missing_skills": sorted(missing_skills),
            "experience_years": parsed_resume["experience_years"],
            "education": parsed_resume["education"],
            "certifications": parsed_resume["certifications"]
        }
