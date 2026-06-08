import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor

# Create output directories
os.makedirs("data/resumes", exist_ok=True)
os.makedirs("data/jds", exist_ok=True)

# Helper function to generate PDF resumes
def generate_pdf_resume(filename, name, category, email, phone, skills, experience_years, education, projects, certifications, summary):
    doc = SimpleDocTemplate(filename, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=24,
        leading=28,
        textColor=HexColor('#1E3A8A'),
        spaceAfter=6
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontSize=12,
        leading=16,
        textColor=HexColor('#4B5563'),
        spaceAfter=15
    )
    
    heading_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontSize=14,
        leading=18,
        textColor=HexColor('#1E3A8A'),
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=HexColor('#1F2937'),
        spaceAfter=6
    )
    
    bullet_style = ParagraphStyle(
        'Bullet',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=HexColor('#1F2937'),
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )

    story = []
    
    # Header
    story.append(Paragraph(name, title_style))
    story.append(Paragraph(f"Category: {category} | Email: {email} | Phone: {phone}", subtitle_style))
    story.append(Spacer(1, 10))
    
    # Professional Summary
    story.append(Paragraph("Professional Summary", heading_style))
    story.append(Paragraph(summary, body_style))
    story.append(Spacer(1, 8))
    
    # Skills
    story.append(Paragraph("Skills & Technologies", heading_style))
    story.append(Paragraph(", ".join(skills), body_style))
    story.append(Spacer(1, 8))
    
    # Experience
    story.append(Paragraph("Professional Experience", heading_style))
    for exp in projects:
        # Repurpose projects as experience descriptions
        story.append(Paragraph(f"<b>{exp['title']}</b> - {experience_years} years total experience profile", body_style))
        story.append(Paragraph(f"<i>Role/Project Description:</i> {exp['desc']}", bullet_style))
        story.append(Spacer(1, 4))
    story.append(Spacer(1, 8))
    
    # Education
    story.append(Paragraph("Education", heading_style))
    for edu in education:
        story.append(Paragraph(f"<b>{edu}</b>", body_style))
    story.append(Spacer(1, 8))
    
    # Certifications
    if certifications:
        story.append(Paragraph("Certifications", heading_style))
        for cert in certifications:
            story.append(Paragraph(f"• {cert}", bullet_style))
            
    doc.build(story)

# Helper function to generate TXT resumes
def generate_txt_resume(filename, name, category, email, phone, skills, experience_years, education, projects, certifications, summary):
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"{name}\n")
        f.write(f"Category: {category}\n")
        f.write(f"Email: {email} | Phone: {phone}\n")
        f.write("="*40 + "\n\n")
        
        f.write("PROFESSIONAL SUMMARY\n")
        f.write(f"{summary}\n\n")
        
        f.write("SKILLS & TECHNOLOGIES\n")
        f.write(f"{', '.join(skills)}\n\n")
        
        f.write("PROFESSIONAL EXPERIENCE\n")
        f.write(f"Total Experience: {experience_years} years\n")
        for exp in projects:
            f.write(f"- {exp['title']}: {exp['desc']}\n")
        f.write("\n")
        
        f.write("EDUCATION\n")
        for edu in education:
            f.write(f"- {edu}\n")
        f.write("\n")
        
        if certifications:
            f.write("CERTIFICATIONS\n")
            for cert in certifications:
                f.write(f"- {cert}\n")
            f.write("\n")

# Resume Database definition
candidates = [
    {
        "name": "Sarah Jenkins",
        "category": "Data Science",
        "email": "sarah.j@example.com",
        "phone": "+1 (555) 019-2834",
        "skills": ["Python", "PyTorch", "SQL", "Scikit-Learn", "pandas", "Machine Learning", "NLP", "Git", "Docker", "Data Visualization"],
        "experience_years": 5,
        "education": ["MS in Data Science - Stanford University", "BS in Computer Science - UC Berkeley"],
        "projects": [
            {"title": "Lead NLP Engineer - TechCorp", "desc": "Led development of custom Transformer-based text classifiers. Optimized inference pipeline using ONNX Runtime, achieving 40% latency reduction. Deployed models via FastAPI on AWS ECS."},
            {"title": "Data Scientist - Analytics LLC", "desc": "Built predictive models for customer churn. Designed and executed A/B testing on pricing models, resulting in a 12% increase in conversion rates. Wrote complex SQL queries to extract data from Snowflake."}
        ],
        "certifications": ["AWS Certified Machine Learning - Specialty", "Google Professional Data Engineer"],
        "summary": "Innovative Data Scientist with 5 years of experience in Machine Learning and Natural Language Processing. Proven track record of building and deploying production-ready deep learning models. Strong analytical skills with expertise in Python, PyTorch, and cloud platforms."
    },
    {
        "name": "David Chen",
        "category": "Software Engineering",
        "email": "dchen@example.com",
        "phone": "+1 (555) 014-9876",
        "skills": ["React", "TypeScript", "Node.js", "Express", "MongoDB", "JavaScript", "HTML5", "CSS3", "Redux", "Docker", "Jest", "Git"],
        "experience_years": 4,
        "education": ["BS in Computer Science - University of Washington"],
        "projects": [
            {"title": "Senior Frontend Developer - InnovateApp", "desc": "Architected modern React/TypeScript dashboard with complex data visualization widgets. Reduced bundle size by 35% using code splitting. Mentored 3 junior developers."},
            {"title": "Full Stack Developer - WebStudio", "desc": "Developed RESTful APIs with Node.js and Express. Integrated Stripe payments and Auth0 authentication. Maintained MongoDB databases with Mongoose schemas."}
        ],
        "certifications": ["Certified Scrum Developer (CSD)"],
        "summary": "Passionate Full Stack Engineer specializing in Frontend Development with React and TypeScript. 4 years of professional experience building responsive, accessible, and fast web applications. Experienced in modern REST architectures."
    },
    {
        "name": "Alex Mercer",
        "category": "Software Engineering",
        "email": "alexm@example.com",
        "phone": "+1 (555) 012-3456",
        "skills": ["Python", "Django", "PostgreSQL", "Docker", "Kubernetes", "AWS", "Go", "Redis", "REST APIs", "CI/CD", "Linux", "Microservices"],
        "experience_years": 8,
        "education": ["BS in Software Engineering - Rochester Institute of Technology"],
        "projects": [
            {"title": "Principal Backend Engineer - CloudScale", "desc": "Designed and implemented microservices using Go and Django. Scaled system throughput by 300% using Redis caching. Managed Kubernetes clusters on AWS EKS."},
            {"title": "Backend Developer - DevShop", "desc": "Built and maintained backend APIs for multiple e-commerce websites. Set up automated CI/CD pipelines using GitHub Actions. Optimized SQL queries, cutting load times in half."}
        ],
        "certifications": ["AWS Certified Solutions Architect - Associate", "Certified Kubernetes Administrator (CKA)"],
        "summary": "Senior Backend Engineer with 8 years of experience building scalable, high-throughput microservices. Expert in backend Python, Go, and DevOps practices including Kubernetes and AWS cloud infrastructure."
    },
    {
        "name": "Emily Watson",
        "category": "Product Management",
        "email": "emily.w@example.com",
        "phone": "+1 (555) 015-6789",
        "skills": ["Product Strategy", "Agile", "Scrum", "Jira", "Product Roadmap", "User Research", "SQL", "A/B Testing", "Tableau", "Market Analysis"],
        "experience_years": 6,
        "education": ["MBA - Kellogg School of Management", "BS in Business Administration - Boston University"],
        "projects": [
            {"title": "Senior Product Manager - FinTech Hub", "desc": "Defined vision and roadmap for a new peer-to-peer payment feature. Drove cross-functional team of 10 engineers and designers. Increased active user metric by 25% in the first quarter post-launch."},
            {"title": "Product Owner - SaaS Solutions", "desc": "Managed backlogs, wrote user stories, and prioritized features. Conducted 30+ customer interviews to validate product requirements. Built analytics dashboards using Tableau."}
        ],
        "certifications": ["Certified Scrum Product Owner (CSPO)", "Pragmatic Institute Certified (Level VI)"],
        "summary": "Strategic Product Manager with 6 years of experience driving SaaS and FinTech product lifecycles. Expert in translating customer feedback into actionable engineering roadmaps. Strong analytical background."
    },
    {
        "name": "Marcus Rodriguez",
        "category": "Human Resources",
        "email": "marcus.r@example.com",
        "phone": "+1 (555) 018-4321",
        "skills": ["Talent Acquisition", "Technical Recruiting", "ATS (Workday)", "Onboarding", "Conflict Resolution", "Performance Management", "LinkedIn Recruiter", "HR Policies"],
        "experience_years": 3,
        "education": ["BS in Human Resource Management - Rutgers University"],
        "projects": [
            {"title": "Technical Recruiter - GlobalCorp", "desc": "Managed full-cycle recruitment for 30+ engineering roles. Reduced average time-to-hire by 15 days by optimizing ATS screening workflow. Conducted onboarding workshops for 100+ new hires."},
            {"title": "HR Generalist - Startup Inc", "desc": "Maintained employee records, facilitated benefits enrollment, and resolved employee relations issues. Coordinated performance review process and updated company handbook."}
        ],
        "certifications": ["SHRM Certified Professional (SHRM-CP)"],
        "summary": "Results-oriented HR professional specializing in Talent Acquisition and recruiting workflows. 3 years of experience helping tech startups and enterprises build world-class engineering teams."
    },
    {
        "name": "Elena Rostova",
        "category": "Data Science",
        "email": "elena.r@example.com",
        "phone": "+1 (555) 011-8899",
        "skills": ["Python", "TensorFlow", "Keras", "Deep Learning", "Computer Vision", "OpenCV", "SQL", "Docker", "PyTorch", "GPU Programming"],
        "experience_years": 6,
        "education": ["PhD in Electrical Engineering - Georgia Tech", "MS in Applied Mathematics - Moscow State University"],
        "projects": [
            {"title": "Senior ML Researcher - VisionSystems", "desc": "Developed real-time object detection models for autonomous vehicle feeds. Implemented custom convolutional layers in TensorFlow, improving mAP by 8%. Distributed training across multi-GPU clusters."},
            {"title": "Computer Vision Engineer - Robotics Labs", "desc": "Programmed robotic arm guidance algorithms using OpenCV and Keras. Designed a calibration system that increased accuracy by 15%."}
        ],
        "certifications": ["NVIDIA Deep Learning Institute Certificate"],
        "summary": "PhD-level Machine Learning Engineer with 6 years of specialized experience in Computer Vision and Deep Learning. Expert in TensorFlow and PyTorch architectures. Author of 3 publications in ML conferences."
    },
    {
        "name": "Rohan Mehta",
        "category": "Data Science",
        "email": "rohan.m@example.com",
        "phone": "+1 (555) 013-4455",
        "skills": ["Python", "SQL", "Pandas", "Scikit-Learn", "Machine Learning", "Feature Engineering", "Data Analytics", "PowerBI", "Stats", "Tableau"],
        "experience_years": 2,
        "education": ["BS in Statistics - University of Michigan"],
        "projects": [
            {"title": "Data Analyst - RetailGiant", "desc": "Created inventory optimization models using Python. Reduced carrying costs by 8% using time-series forecasting. Developed interactive executive dashboards in PowerBI."},
            {"title": "Junior Data Scientist - Marketing Agency", "desc": "Conducted market basket analysis and customer segmentation. Built regression models to predict campaign performance."}
        ],
        "certifications": [],
        "summary": "Detail-oriented Data Analyst with 2 years of experience in statistical analysis and machine learning model construction. Proficient in Pandas, SQL, and data visualization tools like PowerBI."
    }
]

# Generate PDF resumes for first 4, TXT resumes for others
for i, c in enumerate(candidates):
    name_slug = c["name"].lower().replace(" ", "_")
    if i % 2 == 0:
        pdf_path = f"data/resumes/{name_slug}_resume.pdf"
        generate_pdf_resume(
            pdf_path, c["name"], c["category"], c["email"], c["phone"],
            c["skills"], c["experience_years"], c["education"], c["projects"],
            c["certifications"], c["summary"]
        )
        print(f"Generated PDF Resume: {pdf_path}")
    else:
        txt_path = f"data/resumes/{name_slug}_resume.txt"
        generate_txt_resume(
            txt_path, c["name"], c["category"], c["email"], c["phone"],
            c["skills"], c["experience_years"], c["education"], c["projects"],
            c["certifications"], c["summary"]
        )
        print(f"Generated TXT Resume: {txt_path}")

# Write Sample Job Descriptions
jds = {
    "senior_data_scientist": """Job Title: Senior Data Scientist / Machine Learning Engineer
Department: AI Research & Development
Required Experience: 5+ years

Role Overview:
We are looking for a Senior Data Scientist to lead our Natural Language Processing (NLP) initiatives. You will design, train, and deploy advanced machine learning models (specifically Transformer-based models and PyTorch pipelines) to extract insights from structured and unstructured text data.

Required Skills:
- Programming: Python, SQL, Git
- Machine Learning & Deep Learning: PyTorch, TensorFlow, Scikit-Learn, NLP, Transformers
- Data Libraries: pandas, numpy, Scikit-Learn
- Deployment & DevOps: Docker, AWS, Cloud Platforms
- Strong background in data visualization and reporting.

Preferred Certifications:
- AWS Certified Machine Learning - Specialty
- Google Cloud Professional Data Engineer or equivalent

Education Requirements:
- MS or PhD in Computer Science, Data Science, Statistics, or a related quantitative field.

Key Responsibilities:
- Lead the implementation of Transformer-based models for text classification and information extraction.
- Design data preprocessing and feature engineering pipelines.
- Collaborate with frontend engineers to build data visualization dashboards.
""",
    "frontend_engineer": """Job Title: Full Stack Developer / React Frontend Specialist
Department: Engineering
Required Experience: 3+ years

Role Overview:
We are seeking a Frontend Engineer with strong React and TypeScript experience. You will collaborate with product designers to implement pixel-perfect user interfaces, custom dashboards, and data visualization components.

Required Skills:
- Frontend: React, TypeScript, JavaScript, HTML5, CSS3, Redux, Tailwind CSS, Jest
- Backend & DB: Node.js, Express, MongoDB
- Tools & DevOps: Git, Docker, REST APIs
- Familiarity with agile workflows and UI design patterns.

Education Requirements:
- BS in Computer Science, Software Engineering, or related technical field.

Key Responsibilities:
- Build highly responsive visual components and interactive data tables.
- Optimize frontend bundles for maximum performance and speed.
- Write Jest unit tests for frontend components.
""",
    "technical_recruiter": """Job Title: Technical Recruiter / HR Specialist
Required Experience: 3+ years

Role Overview:
We are hiring a Technical Recruiter to manage full-cycle hiring processes for engineering, data science, and product roles. You will screen resumes, conduct initial interviews, and collaborate with hiring managers.

Required Skills:
- Recruitment: Talent Acquisition, Technical Recruiting, ATS (Workday), LinkedIn Recruiter
- General HR: Performance Management, HR Policies, Conflict Resolution, Onboarding
- Tools: Microsoft Office, Slack, Jira

Education Requirements:
- BS in Human Resource Management, Business Administration, or Psychology.
"""
}

for title, jd_text in jds.items():
    path = f"data/jds/{title}_jd.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(jd_text)
    print(f"Generated Job Description: {path}")

print("All mock data generated successfully!")
