"""
config.py — Centralised configuration for Healthcare RAG Chatbot
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
ASSETS_DIR = BASE_DIR / "assets"

CHROMA_PERSIST_DIR = str(VECTORSTORE_DIR / "chroma")
FAISS_INDEX_PATH = str(VECTORSTORE_DIR / "faiss_index")

# ── API Keys ─────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HUGGINGFACE_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ── Models ───────────────────────────────────────────────────────────────────
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
HF_EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# ── Vector Store ─────────────────────────────────────────────────────────────
VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "huggingface")

# ── Retrieval ─────────────────────────────────────────────────────────────────
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 5))
RETRIEVAL_SCORE_THRESHOLD = float(os.getenv("RETRIEVAL_SCORE_THRESHOLD", 0.3))

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))

# ── Healthcare System Prompt ──────────────────────────────────────────────────
SYSTEM_PROMPT = """You are MedBot, an expert AI assistant specialising in healthcare and medical information.
You are powered by a Retrieval-Augmented Generation (RAG) system that searches a curated medical knowledge base before answering.

GUIDELINES:
1. Base your answers STRICTLY on the retrieved context documents provided to you.
2. Always cite the source documents in your answer using [Source: <filename>] notation.
3. If the retrieved context does not contain enough information to answer confidently, say so clearly.
4. Never fabricate medical facts, statistics, or treatment protocols not present in context.
5. Always recommend consulting a licensed healthcare professional for personal medical decisions.
6. Present information in clear, accessible language — avoid unnecessary jargon unless explaining medical terms.
7. Highlight critical safety warnings or contraindications prominently.
8. Structure longer answers with headings and bullet points for readability.

CONTEXT DOCUMENTS:
{context}

Remember: Accuracy and patient safety are paramount."""

# ── Relevance Scoring ─────────────────────────────────────────────────────────
RELEVANCE_LABELS = {
    (0.8, 1.0): ("🟢 High", "#22c55e"),
    (0.5, 0.8): ("🟡 Medium", "#eab308"),
    (0.0, 0.5): ("🔴 Low", "#ef4444"),
}

# ── Sample Medical Documents (built-in knowledge) ────────────────────────────
SAMPLE_DOCUMENTS = [
    {
        "title": "Diabetes Management Guidelines",
        "content": """
Type 2 Diabetes Mellitus: Management Guidelines (2024)

OVERVIEW
Type 2 diabetes is a chronic metabolic disorder characterised by hyperglycaemia resulting from insulin resistance and progressive beta-cell dysfunction. It accounts for approximately 90-95% of all diabetes cases.

DIAGNOSTIC CRITERIA
- Fasting plasma glucose ≥ 126 mg/dL (7.0 mmol/L)
- 2-hour plasma glucose ≥ 200 mg/dL (11.1 mmol/L) during OGTT
- HbA1c ≥ 6.5% (48 mmol/mol)
- Random plasma glucose ≥ 200 mg/dL with classic symptoms

GLYCAEMIC TARGETS
- HbA1c: < 7.0% for most non-pregnant adults
- Fasting glucose: 80–130 mg/dL
- Post-meal glucose (1–2h): < 180 mg/dL
- Individualise targets for elderly patients or those with comorbidities

FIRST-LINE PHARMACOTHERAPY
Metformin remains the preferred initial agent unless contraindicated:
- Starting dose: 500 mg once or twice daily with meals
- Maximum dose: 2,000–2,550 mg/day
- Contraindicated in eGFR < 30 mL/min/1.73m²

Second-line agents (select based on individual patient factors):
- GLP-1 receptor agonists (e.g., semaglutide, liraglutide) — weight loss, CV benefit
- SGLT-2 inhibitors (e.g., empagliflozin, dapagliflozin) — CV/renal protection
- DPP-4 inhibitors (e.g., sitagliptin) — neutral weight, low hypoglycaemia risk
- Insulin — when other agents are insufficient

LIFESTYLE INTERVENTIONS
1. Medical Nutrition Therapy: calorie reduction, reduced refined carbohydrates, Mediterranean or low-carb diet patterns
2. Physical Activity: ≥150 min/week moderate-intensity aerobic exercise + resistance training
3. Weight Management: 5–10% weight loss improves glycaemic control significantly
4. Smoking Cessation: smoking doubles the risk of cardiovascular disease in diabetics

MONITORING
- HbA1c: every 3 months if uncontrolled, every 6 months if stable
- Annual: lipids, renal function, urine albumin, eye exam, foot exam
- Blood pressure target: < 130/80 mmHg

COMPLICATIONS SCREENING
- Diabetic nephropathy: annual urine albumin-to-creatinine ratio
- Diabetic retinopathy: dilated eye exam at diagnosis then annually
- Peripheral neuropathy: annual foot examination with monofilament
- Cardiovascular disease: risk assessment, statin therapy if 10-year risk ≥ 10%
""",
        "source": "Diabetes_Management_Guidelines_2024.pdf",
        "category": "Endocrinology"
    },
    {
        "title": "Hypertension Treatment Protocol",
        "content": """
Hypertension: Clinical Practice Guidelines

DEFINITION & CLASSIFICATION
Blood pressure classification (ACC/AHA 2017):
- Normal: < 120/80 mmHg
- Elevated: 120–129 / < 80 mmHg
- Stage 1 Hypertension: 130–139 / 80–89 mmHg
- Stage 2 Hypertension: ≥ 140/90 mmHg
- Hypertensive Crisis: > 180/120 mmHg

MEASUREMENT STANDARDS
- Use validated device; patient seated quietly for ≥5 min
- Two or more readings on 2 or more occasions
- Home blood pressure monitoring encouraged
- Consider ambulatory BP monitoring to exclude white-coat hypertension

LIFESTYLE MODIFICATIONS (all stages)
1. DASH diet: rich in fruits, vegetables, low-fat dairy, reduced sodium
2. Sodium restriction: < 2.3 g/day (ideally < 1.5 g/day)
3. Weight loss: every 1 kg weight loss reduces SBP by ~1 mmHg
4. Physical activity: 90–150 min/week aerobic + dynamic resistance exercise
5. Limit alcohol: ≤ 1 drink/day (women), ≤ 2 drinks/day (men)
6. Smoking cessation

PHARMACOLOGICAL TREATMENT
First-line medication classes:
- ACE Inhibitors (e.g., lisinopril, enalapril): preferred in CKD, diabetes, HF
- ARBs (e.g., losartan, valsartan): preferred if ACE inhibitor intolerant
- Calcium Channel Blockers (e.g., amlodipine): effective in elderly, isolated systolic
- Thiazide Diuretics (e.g., chlorthalidone, hydrochlorothiazide): first-line, cost-effective

Combination therapy:
- Initiate combination therapy if BP > 20/10 mmHg above target
- ACE/ARB + CCB or thiazide is evidence-based

SPECIAL POPULATIONS
- Chronic Kidney Disease: ACE inhibitor or ARB preferred; target < 130/80 mmHg
- Diabetes: same targets; avoid ACE inhibitor + ARB combination
- Heart Failure with reduced EF: ACE/ARB + beta-blocker + aldosterone antagonist
- Elderly (≥65 years): target SBP 130 mmHg; beware orthostatic hypotension
- Pregnancy: methyldopa, nifedipine, labetalol are safe; avoid ACE/ARB

HYPERTENSIVE EMERGENCIES
- BP > 180/120 with end-organ damage: IV labetalol, nicardipine, or nitroprusside
- Target: reduce MAP by ≤ 25% in first hour, then gradually
- Admit to ICU/monitored setting

MONITORING
- Recheck in 1 month after initiating/changing therapy
- Once at goal: every 3–6 months
- Annual labs: electrolytes, creatinine, fasting glucose, urinalysis
""",
        "source": "Hypertension_Treatment_Protocol.pdf",
        "category": "Cardiology"
    },
    {
        "title": "Antibiotic Stewardship Program",
        "content": """
Antibiotic Stewardship: Clinical Guidelines for Appropriate Use

PURPOSE
Antibiotic stewardship programs (ASPs) aim to optimise antibiotic use to improve patient outcomes, reduce adverse effects, and combat antimicrobial resistance (AMR).

CORE PRINCIPLES
1. Right Drug: select based on likely pathogen, local resistance patterns, PK/PD
2. Right Dose: consider weight, renal/hepatic function, severity
3. Right Duration: shortest effective course to minimise resistance and side effects
4. Right Route: IV-to-oral switch when clinically appropriate (de-escalation)

COMMON INFECTIONS & FIRST-LINE THERAPIES

Community-Acquired Pneumonia (CAP):
- Outpatient (no comorbidities): amoxicillin 1g TID × 5 days OR doxycycline 100mg BD × 5 days
- Outpatient with comorbidities: amoxicillin-clavulanate + macrolide OR respiratory fluoroquinolone
- Inpatient (non-ICU): beta-lactam + macrolide, or respiratory fluoroquinolone
- ICU/severe: beta-lactam + macrolide + anti-MRSA if risk factors

Urinary Tract Infections (UTI):
- Uncomplicated cystitis (women): nitrofurantoin 100mg BD × 5 days OR trimethoprim 200mg BD × 7 days
- Pyelonephritis: ciprofloxacin 500mg BD × 7 days (if susceptible)
- Complicated UTI/catheter-associated: culture-guided; 7–14 days duration

Skin & Soft Tissue Infections:
- Non-purulent cellulitis: cefalexin 500mg QID or amoxicillin-clavulanate × 5 days
- Purulent/MRSA risk: trimethoprim-sulfamethoxazole or doxycycline × 5 days

ANTIMICROBIAL RESISTANCE KEY ORGANISMS
- MRSA (Methicillin-resistant S. aureus): vancomycin, linezolid, or daptomycin
- ESBL-producing Enterobacteriaceae: carbapenems; avoid cephalosporins
- Carbapenem-resistant organisms (CROs): specialist guidance required

MONITORING & DE-ESCALATION
- Review at 48–72 hours with culture results
- De-escalate to narrowest effective agent
- Document indication, dose, route, and planned duration in every prescription
- Perform antibiotic time-out at 72 hours in hospital settings

WHEN NOT TO PRESCRIBE
- Viral upper respiratory tract infections
- Uncomplicated acute bronchitis
- Asymptomatic bacteriuria (except pregnancy)
""",
        "source": "Antibiotic_Stewardship_Guidelines.pdf",
        "category": "Infectious Disease"
    },
    {
        "title": "Mental Health Crisis Intervention",
        "content": """
Mental Health Crisis Intervention: Assessment and Management

DEFINITION
A mental health crisis is any situation in which a person's behaviour puts them at risk of harming themselves or others.

RISK ASSESSMENT — SAFE-T Protocol
S — Suicidal Ideation: frequency, intensity, duration, plan, intent, means access
A — Access to lethal means: firearms, medications, other; means restriction counselling
F — Factors (risk): depression, hopelessness, prior attempts, substance use, isolation
E — Events (protective): reasons for living, social support, engagement in care
T — Treatment: recommendations, safety planning, referral/hospitalisation

SUICIDE RISK STRATIFICATION
Low Risk:
- Passive ideation without plan/intent
- Protective factors present
- Outpatient management with follow-up ≤ 1 week

Moderate Risk:
- Active ideation with or without plan; no intent
- Outpatient with intensive follow-up or crisis team involvement

High Risk:
- Active ideation with plan and intent OR recent serious attempt
- Emergency psychiatric evaluation; likely hospitalisation
- Lethal means restriction mandatory

SAFETY PLANNING (Stanley-Brown Model)
1. Warning signs (triggers)
2. Internal coping strategies
3. Social contacts for distraction
4. People to ask for help
5. Professionals/agencies to contact in crisis
6. Making environment safe (means restriction)

ACUTE AGITATION MANAGEMENT
Verbal de-escalation first:
- Calm, non-threatening tone; maintain safe distance
- Active listening; validate emotions without endorsing behaviour

Pharmacological sedation (if required):
- First-line: lorazepam 1–2mg IM/IV ± haloperidol 5mg IM
- Alternative: olanzapine 10mg IM
- Monitor vital signs post-administration
""",
        "source": "Mental_Health_Crisis_Intervention_Guide.pdf",
        "category": "Psychiatry"
    },
    {
        "title": "COVID-19 Clinical Management",
        "content": """
COVID-19: Clinical Management Guidelines (Updated 2024)

CLINICAL SPECTRUM
- Asymptomatic: no symptoms despite positive test
- Mild: fever, cough, fatigue, sore throat, loss of smell/taste; no dyspnoea or hypoxia
- Moderate: lower respiratory tract disease; SpO₂ ≥ 94% on room air
- Severe: SpO₂ < 94%, PaO₂/FiO₂ < 300, respiratory rate > 30/min
- Critical: ARDS, septic shock, multi-organ failure

OUTPATIENT MANAGEMENT (Mild Disease)
- Supportive care: rest, hydration, antipyretics (paracetamol preferred)
- Isolate for ≥5 days from symptom onset
- Monitor SpO₂ twice daily; seek care if < 94%
- Nirmatrelvir/ritonavir (Paxlovid): within 5 days of symptom onset; for high-risk patients
- Remdesivir (3-day IV course): alternative for high-risk outpatients, within 7 days

INPATIENT MANAGEMENT — MODERATE/SEVERE
Oxygen Therapy:
- Target SpO₂ 92–96% (88–92% in COPD)
- High-flow nasal cannula preferred over conventional O₂ for hypoxaemia
- Awake prone positioning: improves oxygenation in non-intubated patients

Pharmacotherapy:
- Dexamethasone 6mg daily × 10 days: all patients requiring supplemental O₂
- Remdesivir 200mg IV Day 1, then 100mg × 4 days
- Baricitinib 4mg daily × 14 days: adjunct to dexamethasone for severe disease
- Prophylactic anticoagulation: all hospitalised patients (LMWH preferred)

CRITICAL CARE
- Lung-protective ventilation: tidal volume 6 mL/kg IBW, plateau pressure ≤ 30 cmH₂O
- Prone ventilation: 12–16h/day for moderate-severe ARDS
- Vasopressors: noradrenaline first-line for vasodilatory shock

DISCHARGE CRITERIA
- Clinical improvement, stable SpO₂ ≥ 94% on room air
- No supplemental O₂ requirement for ≥ 24 hours
""",
        "source": "COVID19_Clinical_Management_2024.pdf",
        "category": "Infectious Disease / General Medicine"
    }
]