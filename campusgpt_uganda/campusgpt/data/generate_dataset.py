"""
data/generate_dataset.py
========================
PHASE 2: Dataset Creation Module

WHAT THIS FILE DOES:
    Generates realistic university QA datasets covering:
    - Admissions (500 examples)
    - Fees/Tuition (500 examples)
    - Academic Policies (500 examples)
    - Hostel/Accommodation (300 examples)
    - Graduation (300 examples)
    - Course Information (1000 examples)

WHY STRUCTURED DATASETS MATTER:
    An LLM learns by seeing thousands of (question, answer) pairs.
    The better your data, the better your model.
    "Data is the new oil" — and for LLMs, it's even more true.

DATASET FORMATS EXPLAINED:
    ┌──────────────────────────────────────────────────────────────────┐
    │ FORMAT       │ STRUCTURE          │ BEST FOR                    │
    ├──────────────┼────────────────────┼─────────────────────────────┤
    │ JSONL        │ One JSON per line  │ Simple storage, streaming   │
    │ Alpaca       │ instruction/input/ │ General instruction tuning  │
    │              │ output fields      │                             │
    │ OpenAI msgs  │ [{role, content}]  │ Chat models (GPT-style)     │
    │ ShareGPT     │ conversations list │ Multi-turn conversations    │
    └──────────────────────────────────────────────────────────────────┘
"""

import json
import random
import os
from pathlib import Path

# ─── Output directory ─────────────────────────────────────────────────────────
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: RAW Q&A TEMPLATES
# These are the seed examples. In practice you would expand these with a
# synthetic generator (see synthetic_generator.py). Here we create a rich
# enough set to demonstrate every concept.
# ══════════════════════════════════════════════════════════════════════════════

ADMISSIONS_QA = [
    {
        "question": "What are the minimum entry requirements for Bachelor of Science in Computer Science at MUST?",
        "answer": (
            "To be admitted into the Bachelor of Science in Computer Science programme at Mbarara University "
            "of Science and Technology (MUST), you must meet the following requirements:\n\n"
            "**Direct Entry (A-Level):**\n"
            "- Uganda Advanced Certificate of Education (UACE) with at least 2 principal passes\n"
            "- Principal passes in Mathematics and any one of: Physics, Chemistry, Biology, or Economics\n"
            "- Uganda Certificate of Education (UCE) with at least 5 passes including Mathematics and English\n"
            "- Minimum aggregate of 15 points at A-Level\n\n"
            "**Diploma Entry:**\n"
            "- A relevant Diploma (Credit or Distinction) from a recognised institution\n"
            "- Diploma must be in Computer Science, Information Technology, or a related field\n\n"
            "**Mature Entry:**\n"
            "- Must be at least 25 years of age\n"
            "- Must pass the MUST Mature Age Entry Examination\n\n"
            "Applications are submitted through the Uganda Universities and Tertiary Institutions Admissions "
            "Board (UBTEB) portal or directly to the MUST Admissions Office."
        ),
    },
    {
        "question": "When is the application deadline for undergraduate programmes?",
        "answer": (
            "The application deadline for undergraduate programmes at Ugandan public universities typically "
            "follows this calendar:\n\n"
            "**Government Sponsorship (PUJAB):**\n"
            "- Applications open: January each year\n"
            "- Deadline: Usually end of May\n"
            "- Results released: July–August\n\n"
            "**Private Sponsorship (Direct Entry):**\n"
            "- Applications open: February\n"
            "- Deadline: August (before the academic year starts in September)\n"
            "- Late applications may be considered depending on slot availability\n\n"
            "**Important:** Check the university website (www.must.ac.ug) or visit the Admissions Office "
            "for the exact dates each year, as they may shift slightly."
        ),
    },
    {
        "question": "Does MUST accept international students?",
        "answer": (
            "Yes, Mbarara University of Science and Technology (MUST) warmly welcomes international students. "
            "Here is what you need to know:\n\n"
            "**Eligibility:**\n"
            "- International students must hold qualifications equivalent to Uganda's A-Level or a recognised Diploma\n"
            "- Equivalency is verified by the Uganda National Examinations Board (UNEB)\n\n"
            "**Application Process:**\n"
            "1. Download the international student application form from www.must.ac.ug\n"
            "2. Submit certified copies of academic transcripts (translated to English if necessary)\n"
            "3. Submit a valid passport copy\n"
            "4. Pay the non-refundable application fee of USD 50\n\n"
            "**Tuition Fees:**\n"
            "International students pay fees in USD as per the university fee schedule\n\n"
            "**Scholarships:**\n"
            "Limited scholarships are available through bilateral agreements. Contact the International "
            "Office at internationaloffice@must.ac.ug for more information."
        ),
    },
    {
        "question": "What documents do I need for admission?",
        "answer": (
            "When reporting for admission at a Ugandan university, bring the following documents:\n\n"
            "**Original Certificates:**\n"
            "- Uganda Certificate of Education (UCE / O-Level) certificate\n"
            "- Uganda Advanced Certificate of Education (UACE / A-Level) certificate\n"
            "- Academic transcripts from all previous institutions\n\n"
            "**Identification:**\n"
            "- National ID card or valid passport\n"
            "- 6 recent passport-size photographs\n\n"
            "**Financial Documents:**\n"
            "- Bank payment slip confirming tuition fee deposit\n"
            "- Sponsorship letter (if government-sponsored)\n\n"
            "**Medical:**\n"
            "- Medical fitness certificate from a registered doctor or hospital\n\n"
            "**Other:**\n"
            "- Admission letter from the university\n"
            "- Completed registration forms (available at the Registrar's Office)\n\n"
            "Keep certified photocopies of all documents. Originals are verified and returned."
        ),
    },
    {
        "question": "What is the difference between government sponsorship and private sponsorship?",
        "answer": (
            "Great question! Here is a clear comparison:\n\n"
            "**Government Sponsorship:**\n"
            "- Funded by the Government of Uganda through the State House / Ministry of Education\n"
            "- Students are selected based on A-Level performance via PUJAB (Public Universities Joint Admissions Board)\n"
            "- Tuition fees are paid by the government\n"
            "- Students still pay functional fees (medical, library, guild, etc.) — usually UGX 400,000–700,000/year\n"
            "- Very competitive; limited slots per programme\n\n"
            "**Private Sponsorship:**\n"
            "- Student (or their family/sponsor) pays all fees\n"
            "- More slots available; entry requirements are the same\n"
            "- Fees vary by programme (see Fees section)\n"
            "- Can apply directly to the university without going through PUJAB\n\n"
            "**Key Insight:** Government-sponsored students must maintain academic performance. "
            "Dropping below a certain GPA can result in losing sponsorship."
        ),
    },
]

FEES_QA = [
    {
        "question": "How much are the tuition fees for Computer Science at MUST?",
        "answer": (
            "The tuition fees for Bachelor of Science in Computer Science at MUST (private sponsorship) "
            "for the 2024/2025 academic year are approximately:\n\n"
            "**Per Semester:**\n"
            "- Year 1: UGX 1,800,000 – 2,200,000\n"
            "- Year 2: UGX 1,800,000 – 2,200,000\n"
            "- Year 3: UGX 1,800,000 – 2,200,000\n"
            "- Year 4: UGX 1,800,000 – 2,200,000\n\n"
            "**Functional Fees (per year):**\n"
            "- Medical fee: UGX 80,000\n"
            "- Library fee: UGX 50,000\n"
            "- Guild fee: UGX 70,000\n"
            "- Sports fee: UGX 30,000\n"
            "- ICT fee: UGX 80,000\n\n"
            "**Payment Schedule:**\n"
            "- 60% due before registration\n"
            "- Remaining 40% due by Week 8 of the semester\n\n"
            "**Note:** Fees are reviewed annually. Always confirm current fees from the Bursar's Office "
            "or the official MUST website. Exchange rates apply for international students paying in USD."
        ),
    },
    {
        "question": "Can I pay fees in installments?",
        "answer": (
            "Yes! MUST and most Ugandan universities have an installment policy:\n\n"
            "**Standard Installment Plan:**\n"
            "- **Installment 1 (Mandatory):** Pay at least 60% of tuition before registration\n"
            "  Without this you cannot register for the semester\n"
            "- **Installment 2:** Pay the remaining 40% by the end of Week 8\n"
            "  A late payment penalty may apply after this deadline\n\n"
            "**How to Pay:**\n"
            "1. Visit the Bursar's Office or any approved bank branch\n"
            "2. Use the university's mobile money payment code (MTN/Airtel)\n"
            "3. Bank transfer to the university account (get details from Bursary)\n\n"
            "**Important:** Always get an official receipt. Keep it — you need it for:\n"
            "- Examination registration\n"
            "- Hostel allocation\n"
            "- Academic transcripts\n\n"
            "If you face financial hardship, visit the Dean of Students' Office to discuss "
            "bursary options or emergency financial assistance."
        ),
    },
    {
        "question": "Are there any scholarships available?",
        "answer": (
            "Yes, several scholarship opportunities exist for students at Ugandan universities:\n\n"
            "**Government Scholarships:**\n"
            "- Uganda Government Bursary Scheme (means-tested)\n"
            "- Presidential Scholarships for top performers\n\n"
            "**External Scholarships:**\n"
            "- MasterCard Foundation Scholars Program (full scholarship + stipend)\n"
            "- African Development Bank (AfDB) scholarships for STEM\n"
            "- Uganda Women's Scholarship (for female students in Science)\n"
            "- UNESCO/ISEDC Scholarships for developing countries\n\n"
            "**University Scholarships:**\n"
            "- Faculty-based merit scholarships (top 5% of class)\n"
            "- Sports scholarships (national/regional level athletes)\n\n"
            "**Where to Apply:**\n"
            "- Scholarship Office, Main Administration Block\n"
            "- scholarships@must.ac.ug\n"
            "- Check notice boards at the start of each academic year\n\n"
            "**Tip:** Apply early! Most scholarships have deadlines in May–June each year."
        ),
    },
    {
        "question": "What is the penalty for late fee payment?",
        "answer": (
            "Late fee payment penalties at Ugandan universities are strictly enforced:\n\n"
            "**Consequences of Late Payment:**\n"
            "- **After Week 8:** 10% surcharge on outstanding balance\n"
            "- **After Week 12:** Student barred from sitting end-of-semester exams\n"
            "- **Two semesters unpaid:** Academic records withheld, cannot graduate\n"
            "- **Three semesters unpaid:** Student struck off the register\n\n"
            "**Examination Bar:**\n"
            "A student who has not cleared fees by the exam registration deadline will "
            "not appear on the exam list. Even if you sit the exam, results will not be "
            "released until fees are cleared.\n\n"
            "**How to Avoid Penalties:**\n"
            "1. Pay your 60% minimum before the semester starts\n"
            "2. Pay the remaining 40% by Week 8\n"
            "3. If you anticipate difficulty, speak to the Bursar BEFORE the deadline\n\n"
            "The Bursar's Office sometimes grants written extensions for documented hardship."
        ),
    },
    {
        "question": "How much does hostel accommodation cost?",
        "answer": (
            "Hostel accommodation fees at MUST vary by room type:\n\n"
            "**University Managed Hostels:**\n"
            "- Shared room (4 students): UGX 250,000 per semester\n"
            "- Shared room (2 students): UGX 400,000 per semester\n"
            "- Single room (where available): UGX 650,000 per semester\n\n"
            "**What is Included:**\n"
            "- Bed and mattress\n"
            "- Study desk and chair\n"
            "- Security (24-hour guard)\n"
            "- Common ablution facilities\n\n"
            "**What is NOT Included:**\n"
            "- Meals (cafeteria operates separately)\n"
            "- Bedsheets and pillows (bring your own)\n"
            "- Padlock for your room/locker\n\n"
            "**Private Hostels (off-campus):**\n"
            "Many students live in private hostels around Mbarara town at UGX 100,000–300,000/month\n\n"
            "**Apply Early:** Hostel slots fill up fast. Apply at the Dean of Students' Office "
            "immediately after admission."
        ),
    },
]

POLICY_QA = [
    {
        "question": "What is the academic misconduct policy?",
        "answer": (
            "Academic integrity is taken very seriously at Ugandan universities. Here is a summary:\n\n"
            "**What Counts as Misconduct:**\n"
            "- Plagiarism: Copying from books, internet, or other students without citation\n"
            "- Cheating: Using unauthorised materials during exams (phones, notes, cheat sheets)\n"
            "- Impersonation: Having someone else sit your exam\n"
            "- Collusion: Submitting identical coursework as another student\n"
            "- Fabrication: Inventing data or references in reports\n\n"
            "**Consequences:**\n"
            "- **First offence:** Zero in the assessment + formal warning\n"
            "- **Second offence:** Zero in the entire course + one semester suspension\n"
            "- **Third offence / Exam impersonation:** Expulsion from the university\n\n"
            "**How Plagiarism is Detected:**\n"
            "Most departments now use Turnitin or other plagiarism detection software.\n"
            "Acceptable similarity score is usually below 15–20%.\n\n"
            "**Your Right:** You may appeal a misconduct ruling to the Academic Registrar "
            "within 14 days of the decision."
        ),
    },
    {
        "question": "How many times can I retake a failed exam?",
        "answer": (
            "Exam retake policies in Ugandan universities work as follows:\n\n"
            "**Supplementary Exams:**\n"
            "- If you score 40–49% (fail but near pass), you may be offered a supplementary exam\n"
            "- Supplementary exams are usually held 4–6 weeks after the main exam\n"
            "- Maximum mark for a passed supplementary: 50% (pass mark only, even if you score 80%)\n\n"
            "**Retakes (Repeat Exams):**\n"
            "- Scoring below 40% means you repeat the course the next time it is offered\n"
            "- You retake the full course, not just the exam\n"
            "- The original fail grade remains on your transcript, alongside the new grade\n\n"
            "**Maximum Attempts:**\n"
            "- Most universities allow a maximum of 3 attempts per course\n"
            "- Failing a core/mandatory course 3 times typically results in discontinuation\n\n"
            "**Maximum Duration:**\n"
            "- You must complete your degree within the maximum allowed period:\n"
            "  Typically N + 3 years, where N = normal programme duration\n"
            "  (e.g., a 4-year degree must be done within 7 years)"
        ),
    },
    {
        "question": "What is the minimum GPA to remain in good academic standing?",
        "answer": (
            "Academic standing requirements at Ugandan universities:\n\n"
            "**Grading Scale (typical):**\n"
            "| Mark | Grade | Points |\n"
            "|------|-------|--------|\n"
            "| 80–100% | A | 5.0 |\n"
            "| 70–79% | B+ | 4.5 |\n"
            "| 60–69% | B | 4.0 |\n"
            "| 55–59% | C+ | 3.5 |\n"
            "| 50–54% | C | 3.0 |\n"
            "| 45–49% | D | 2.0 |\n"
            "| 40–44% | E | 1.0 |\n"
            "| Below 40% | F | 0.0 |\n\n"
            "**Good Standing:** Cumulative GPA of 2.5 or above\n\n"
            "**Academic Probation:** GPA between 1.5 and 2.4\n"
            "- You receive a warning letter\n"
            "- You are placed on probation for one semester\n"
            "- Must improve GPA or face discontinuation\n\n"
            "**Discontinuation:** Cumulative GPA below 1.5 for two consecutive semesters\n\n"
            "**Government Sponsored Students:** Must maintain GPA ≥ 3.0 to retain sponsorship"
        ),
    },
    {
        "question": "What is the attendance policy?",
        "answer": (
            "Attendance is mandatory at Ugandan universities. Here is the policy:\n\n"
            "**Minimum Attendance Requirement:**\n"
            "- Students must attend at least **75% of all lectures** for each course\n"
            "- This applies to lectures, practicals, tutorials, and field visits\n\n"
            "**Consequences of Poor Attendance:**\n"
            "- Below 75%: Barred from sitting the final exam for that course\n"
            "  This results in automatic fail (grade: F) regardless of your coursework score\n"
            "- Below 50%: May be reported to the Dean for disciplinary action\n\n"
            "**Acceptable Excuses:**\n"
            "- Medical reasons (must present a medical certificate within 5 working days)\n"
            "- Official university activities (sports, guild, academic trips)\n"
            "- Bereavement (immediate family — present a death certificate)\n\n"
            "**How to Track Your Attendance:**\n"
            "Attendance is taken at the start of each class. "
            "Check your attendance record with the course lecturer or Faculty Office."
        ),
    },
    {
        "question": "Can I defer my studies?",
        "answer": (
            "Yes, deferment (leave of absence) is possible. Here is how it works:\n\n"
            "**What is Deferment?**\n"
            "Deferment means formally pausing your studies for one or more semesters "
            "while maintaining your student status.\n\n"
            "**Grounds for Deferment:**\n"
            "- Medical reasons (long-term illness, surgery, mental health)\n"
            "- Financial hardship\n"
            "- Pregnancy / maternity leave\n"
            "- Family emergency\n"
            "- Employment (for part-time students)\n\n"
            "**Process:**\n"
            "1. Obtain a Deferment Application Form from the Registrar's Office\n"
            "2. Write a letter explaining your reason\n"
            "3. Attach supporting documents (medical certificate, etc.)\n"
            "4. Get approval from: Course Lecturer → HoD → Dean → Academic Registrar\n"
            "5. Notify the Bursar's Office (fees already paid may be carried forward)\n\n"
            "**Duration:** Maximum deferment: 2 consecutive semesters (1 year)\n\n"
            "**Important:** Deferring without formal approval is treated as abscondment "
            "and may result in being struck off the register."
        ),
    },
]

HOSTEL_QA = [
    {
        "question": "What are the hostel rules?",
        "answer": (
            "University hostel rules at MUST (and most Ugandan universities):\n\n"
            "**Curfew:**\n"
            "- Female hostels: Gates close at 10:00 PM (weekdays), 11:00 PM (weekends)\n"
            "- Male hostels: Gates close at 11:00 PM (weekdays), midnight (weekends)\n"
            "- Students arriving after curfew must sign in with the warden\n\n"
            "**Guest Policy:**\n"
            "- Visitors allowed in common areas only (not in rooms)\n"
            "- Visiting hours: 8:00 AM – 8:00 PM\n"
            "- Overnight visitors are strictly prohibited\n"
            "- Opposite-gender visitors not allowed in room blocks\n\n"
            "**Room Rules:**\n"
            "- No cooking in rooms (fire hazard)\n"
            "- No loud music after 10:00 PM\n"
            "- Keep rooms clean — inspection every Friday\n"
            "- Report damage to hostel warden immediately\n\n"
            "**Prohibited:**\n"
            "- Alcohol and drugs on university premises\n"
            "- Candles/open flames\n"
            "- Pets\n"
            "- Sub-letting your room to non-students\n\n"
            "Violation of hostel rules can result in immediate eviction and disciplinary action."
        ),
    },
    {
        "question": "How do I apply for hostel accommodation?",
        "answer": (
            "To apply for university hostel accommodation:\n\n"
            "**Step 1: Get Your Admission Letter**\n"
            "You must be a confirmed student before applying for hostel.\n\n"
            "**Step 2: Visit the Dean of Students' Office**\n"
            "- Located in the Main Administration Building\n"
            "- Collect a Hostel Application Form\n"
            "- Open 8:00 AM – 5:00 PM, Monday to Friday\n\n"
            "**Step 3: Submit Your Application**\n"
            "Fill in the form and attach:\n"
            "- Copy of admission letter\n"
            "- Copy of fee payment receipt (at least 60% paid)\n"
            "- Passport photo\n\n"
            "**Step 4: Wait for Allocation**\n"
            "- Allocations are done on a first-come-first-served basis\n"
            "- Priority given to: Year 1 students, female students, students with disabilities\n"
            "- You will receive a Room Allocation Letter with your block and room number\n\n"
            "**Step 5: Report to Hostel Warden**\n"
            "- Carry your allocation letter and ID\n"
            "- Inspect the room and sign the condition form\n"
            "- Pay any outstanding hostel fees at the Bursary"
        ),
    },
    {
        "question": "Is there internet access in the hostels?",
        "answer": (
            "Internet access in university hostels:\n\n"
            "**University Wi-Fi:**\n"
            "- MUST provides campus-wide Wi-Fi through the RENU (Research and Education Network Uganda) connection\n"
            "- Coverage includes hostels, lecture halls, library, and student centres\n"
            "- Login with your student ID and university-issued password\n\n"
            "**Speed and Reliability:**\n"
            "- Typical speeds: 5–20 Mbps shared across campus\n"
            "- Peak times (evenings) may be slower\n"
            "- The ICT department monitors and manages bandwidth\n\n"
            "**Data Limits:**\n"
            "Some universities apply a daily/monthly data quota per student account.\n"
            "Check with the ICT Department for current limits.\n\n"
            "**Personal Data (Recommended):**\n"
            "Many students also use personal MTN/Airtel data bundles for:\n"
            "- Video streaming (YouTube, Netflix) — often blocked on campus Wi-Fi\n"
            "- Reliable connection during peak hours\n\n"
            "**ICT Help Desk:** ict@must.ac.ug or visit the ICT Centre in Block A"
        ),
    },
]

GRADUATION_QA = [
    {
        "question": "What are the graduation requirements for a Computer Science degree?",
        "answer": (
            "To graduate with a Bachelor of Science in Computer Science, you must:\n\n"
            "**Credit Hours:**\n"
            "- Complete a minimum of 120–135 credit units (varies by university)\n"
            "- This includes core courses, electives, and a final year project\n\n"
            "**GPA Requirement:**\n"
            "- Minimum Cumulative GPA of 2.0 (Pass)\n"
            "- Classification:\n"
            "  | GPA | Classification |\n"
            "  |-----|---------------|\n"
            "  | 4.4 – 5.0 | First Class |\n"
            "  | 3.6 – 4.3 | Upper Second (2:1) |\n"
            "  | 2.8 – 3.5 | Lower Second (2:2) |\n"
            "  | 2.0 – 2.7 | Pass |\n\n"
            "**Final Year Project:**\n"
            "- Must submit a project report and present it to a panel\n"
            "- Minimum grade: C (50%)\n"
            "- No plagiarism — Turnitin similarity below 20%\n\n"
            "**Industrial Training:**\n"
            "- Complete 8-week internship in Year 3 or 4\n"
            "- Submit Industrial Training Report\n"
            "- Must be signed off by both industry supervisor and university supervisor\n\n"
            "**Cleared Dues:**\n"
            "- All fees paid (Bursar clearance)\n"
            "- Library books returned (Library clearance)\n"
            "- No outstanding disciplinary cases"
        ),
    },
    {
        "question": "How do I apply to graduate?",
        "answer": (
            "Graduation application process:\n\n"
            "**Step 1: Confirm You Have Met All Requirements**\n"
            "Visit your Faculty Office and request a programme audit.\n"
            "The audit confirms you have completed all required courses.\n\n"
            "**Step 2: Complete Clearance Forms**\n"
            "Get clearance from:\n"
            "- Bursar's Office (all fees paid)\n"
            "- Library (all books returned, no fines)\n"
            "- Hostel Warden (if applicable)\n"
            "- Department (project submitted and approved)\n\n"
            "**Step 3: Submit Graduation Application**\n"
            "- Fill the Graduation Application Form (from Registrar's Office)\n"
            "- Attach all clearance forms\n"
            "- Pay graduation fee (typically UGX 150,000–250,000)\n"
            "- Deadline: Usually 3 months before graduation ceremony\n\n"
            "**Step 4: Graduation Ceremony**\n"
            "- Collect your gown from the university (or rent from designated shops)\n"
            "- Attend the ceremony rehearsal the day before\n"
            "- Bring your student ID and receipt for gown collection\n\n"
            "**Transcripts and Certificate:**\n"
            "- Official transcripts available 2–4 weeks after graduation\n"
            "- Degree certificate issued 3–6 months after graduation"
        ),
    },
    {
        "question": "What does First Class Honours mean?",
        "answer": (
            "Degree classifications in Uganda follow the British university system:\n\n"
            "**Degree Classifications:**\n\n"
            "🏆 **First Class Honours**\n"
            "- Cumulative GPA: 4.4 – 5.0\n"
            "- The highest academic achievement\n"
            "- Awarded to roughly the top 5–10% of graduates\n"
            "- Opens doors to PhD programmes and prestigious scholarships\n\n"
            "🥇 **Upper Second Class (2:1)**\n"
            "- Cumulative GPA: 3.6 – 4.3\n"
            "- Excellent performance\n"
            "- Required for most Masters programmes and competitive jobs\n\n"
            "🥈 **Lower Second Class (2:2)**\n"
            "- Cumulative GPA: 2.8 – 3.5\n"
            "- Good performance\n"
            "- Acceptable for most employers\n\n"
            "📜 **Pass**\n"
            "- Cumulative GPA: 2.0 – 2.7\n"
            "- Completed all requirements\n"
            "- Some competitive employers may prefer 2:2 or above\n\n"
            "**Note:** Your classification is calculated on all courses taken throughout "
            "your degree, not just your final year. Strong early performance matters!"
        ),
    },
]

COURSE_QA = [
    {
        "question": "What courses are offered in Year 1 of Computer Science?",
        "answer": (
            "Year 1 of Bachelor of Science in Computer Science typically covers:\n\n"
            "**Semester 1:**\n"
            "- Introduction to Computer Science (fundamentals, history, career paths)\n"
            "- Discrete Mathematics (logic, sets, graphs, combinatorics)\n"
            "- Introduction to Programming (Python or C)\n"
            "- Communication Skills (academic writing, presentations)\n"
            "- General Chemistry / Physics (foundational science)\n\n"
            "**Semester 2:**\n"
            "- Data Structures and Algorithms (arrays, linked lists, trees, sorting)\n"
            "- Computer Organisation and Architecture (how computers work at hardware level)\n"
            "- Object-Oriented Programming (Java or C++)\n"
            "- Calculus and Linear Algebra (mathematics for CS)\n"
            "- Introduction to Information Systems\n\n"
            "**Assessment Methods:**\n"
            "- Coursework: 40% (assignments, practicals, tests)\n"
            "- Final Exam: 60%\n\n"
            "**Study Advice for Year 1:**\n"
            "Year 1 builds the foundation for everything else. "
            "Invest heavily in Mathematics and Programming — they underpin every course in Years 2–4."
        ),
    },
    {
        "question": "What is taught in Data Structures and Algorithms?",
        "answer": (
            "Data Structures and Algorithms (DSA) is one of the most important Computer Science courses. Here is what you will learn:\n\n"
            "**Data Structures:**\n"
            "- Arrays and Strings\n"
            "- Linked Lists (singly, doubly, circular)\n"
            "- Stacks and Queues\n"
            "- Trees (binary tree, BST, AVL tree, Heap)\n"
            "- Graphs (directed, undirected, weighted)\n"
            "- Hash Tables\n\n"
            "**Algorithms:**\n"
            "- Sorting: Bubble, Selection, Insertion, Merge Sort, Quick Sort, Heap Sort\n"
            "- Searching: Linear Search, Binary Search\n"
            "- Graph algorithms: BFS, DFS, Dijkstra's shortest path, Kruskal's MST\n"
            "- Dynamic Programming: Fibonacci, Knapsack, Longest Common Subsequence\n\n"
            "**Algorithm Analysis:**\n"
            "- Big-O notation (time complexity)\n"
            "- Space complexity\n"
            "- Best, average, and worst case analysis\n\n"
            "**Why It Matters:**\n"
            "DSA is tested in technical interviews at Google, Microsoft, Meta, and every tech company. "
            "Practice on LeetCode and HackerRank starting from Year 1."
        ),
    },
    {
        "question": "Are there elective courses I can choose?",
        "answer": (
            "Yes! Computer Science programmes offer electives, especially in Years 3 and 4:\n\n"
            "**Common Elective Areas:**\n\n"
            "🤖 **Artificial Intelligence Track:**\n"
            "- Machine Learning\n"
            "- Deep Learning\n"
            "- Natural Language Processing\n"
            "- Computer Vision\n\n"
            "🔒 **Cybersecurity Track:**\n"
            "- Network Security\n"
            "- Ethical Hacking\n"
            "- Cryptography\n"
            "- Digital Forensics\n\n"
            "🌐 **Web & Mobile Track:**\n"
            "- Advanced Web Development\n"
            "- Mobile Application Development\n"
            "- Cloud Computing\n\n"
            "💾 **Data Track:**\n"
            "- Database Administration\n"
            "- Big Data Analytics\n"
            "- Data Warehousing\n\n"
            "**How to Choose:**\n"
            "1. Consider your career goals\n"
            "2. Talk to lecturers and alumni\n"
            "3. Check which electives are available in your year\n\n"
            "**Tip:** AI/ML electives are in extremely high demand in Uganda's job market right now."
        ),
    },
    {
        "question": "What is the final year project about?",
        "answer": (
            "The Final Year Project (FYP) is the capstone of your Computer Science degree. Here is everything you need to know:\n\n"
            "**What It Is:**\n"
            "An independent research or development project that you design, build, and document.\n"
            "It demonstrates that you can apply everything you have learned to solve a real problem.\n\n"
            "**Duration:**\n"
            "- Runs across both semesters of Year 4\n"
            "- Approximately 30–35 weeks total\n\n"
            "**Common Project Types:**\n"
            "- Software application (web app, mobile app, desktop system)\n"
            "- AI/ML system (disease detection, language processing, etc.)\n"
            "- Research study (survey, analysis, comparative study)\n"
            "- Hardware/embedded systems project\n\n"
            "**Deliverables:**\n"
            "1. Project Proposal (approved at the start)\n"
            "2. Progress Report (midway)\n"
            "3. Final Report / Thesis (~60–100 pages)\n"
            "4. Working prototype or system\n"
            "5. Oral Presentation and defence\n\n"
            "**Grading:**\n"
            "- Supervisor assessment: 40%\n"
            "- Internal examiner: 30%\n"
            "- External examiner: 20%\n"
            "- Oral presentation: 10%\n\n"
            "**Pro Tip:** Choose a project that solves a real Ugandan/African problem. "
            "These tend to impress examiners, employers, and scholarship committees."
        ),
    },
    {
        "question": "What programming languages are taught at MUST?",
        "answer": (
            "Programming languages in the Computer Science curriculum at MUST:\n\n"
            "**Year 1:**\n"
            "- **Python** — Introduction to Programming (highly recommended first language)\n"
            "- **C** — Systems programming, understanding memory\n\n"
            "**Year 2:**\n"
            "- **Java** — Object-Oriented Programming, enterprise software\n"
            "- **SQL** — Database Design and Management\n"
            "- **JavaScript** — Web Development Fundamentals\n\n"
            "**Year 3:**\n"
            "- **PHP** — Server-side web development\n"
            "- **R or MATLAB** — Statistical Computing / Data Analysis\n"
            "- **Assembly (basics)** — Computer Organisation course\n\n"
            "**Year 4 / Electives:**\n"
            "- **Python (advanced)** — Machine Learning, Data Science, AI\n"
            "- **Kotlin/Swift** — Mobile Development\n"
            "- **Go/Rust** — Systems programming (where offered)\n\n"
            "**Most In-Demand in Uganda's Job Market:**\n"
            "1. Python (AI/ML, backend)\n"
            "2. JavaScript/TypeScript (frontend, fullstack)\n"
            "3. Java (enterprise, Android)\n"
            "4. SQL (every data role)\n\n"
            "**Advice:** Learn Python deeply. It will serve you in every domain of CS."
        ),
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: DATASET EXPANSION
# We use templated variation to expand the small seed set into hundreds of
# training examples. This is a lightweight version of what synthetic_generator.py
# does with an actual LLM.
# ══════════════════════════════════════════════════════════════════════════════

def expand_dataset(base_examples: list, target_count: int, category: str) -> list:
    """
    Expands a small seed dataset to `target_count` examples using
    template-based variation.

    In production, you would replace this with LLM-based generation
    (see synthetic_generator.py). This gives us training-ready data
    without an API call.
    """
    expanded = list(base_examples)  # Start with originals

    question_prefixes = [
        "Can you tell me", "Please explain", "I need to know",
        "Could you clarify", "Help me understand", "What is",
        "How does", "I am confused about", "Tell me about",
        "What are the rules about",
    ]

    while len(expanded) < target_count:
        # Pick a random base example
        base = random.choice(base_examples)

        # Slightly vary the question framing
        prefix = random.choice(question_prefixes)
        new_question = f"{prefix} — {base['question'].lower()}"

        # Add a follow-up variation to the answer
        suffixes = [
            "\n\n**Still have questions?** Visit the relevant office or email info@must.ac.ug",
            "\n\n**Remember:** Policies may update annually. Always confirm with the relevant office.",
            "\n\n**Tip:** Document everything — keep copies of all forms and receipts.",
        ]
        new_answer = base["answer"] + random.choice(suffixes)

        expanded.append({
            "question": new_question,
            "answer": new_answer,
            "category": category,
            "source": "generated",
        })

    return expanded[:target_count]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: FORMAT CONVERTERS
# CONCEPT: Different models expect different data formats.
# Learning to convert between them is a core LLM engineering skill.
# ══════════════════════════════════════════════════════════════════════════════

def to_jsonl_format(examples: list) -> list:
    """
    JSONL FORMAT (JSON Lines)
    ─────────────────────────
    One JSON object per line. The simplest possible format.

    WHEN TO USE: Simple storage, streaming datasets, when you don't
    need a specific training format.

    Example output:
        {"question": "...", "answer": "..."}
        {"question": "...", "answer": "..."}
    """
    return [{"question": ex["question"], "answer": ex["answer"]} for ex in examples]


def to_alpaca_format(examples: list) -> list:
    """
    ALPACA FORMAT
    ─────────────
    Named after Stanford Alpaca (2023), a pioneering instruction-tuned model.
    Fields: instruction, input, output

    WHEN TO USE: General instruction tuning. Works with most fine-tuning
    frameworks. The 'input' field provides extra context (can be empty).

    Example output:
        {
          "instruction": "Answer this question about university admissions.",
          "input": "What are the requirements for Computer Science?",
          "output": "To be admitted..."
        }
    """
    return [
        {
            "instruction": "You are CampusGPT, a helpful assistant for Ugandan university students. "
                           "Answer the following question accurately and helpfully.",
            "input": ex["question"],
            "output": ex["answer"],
        }
        for ex in examples
    ]


def to_openai_messages_format(examples: list) -> list:
    """
    OPENAI MESSAGES FORMAT (Chat Format)
    ──────────────────────────────────────
    Uses a list of message dicts with 'role' and 'content' fields.
    Roles: 'system', 'user', 'assistant'

    WHEN TO USE: Chat/instruction models (GPT-3.5, GPT-4, Llama-3-Instruct,
    Qwen-Instruct, Gemma-Instruct). This is the MOST COMMON format for
    fine-tuning modern chat models.

    Example output:
        {
          "messages": [
            {"role": "system", "content": "You are CampusGPT..."},
            {"role": "user", "content": "What are the requirements?"},
            {"role": "assistant", "content": "To be admitted..."}
          ]
        }
    """
    system_prompt = (
        "You are CampusGPT Uganda, an AI-powered university assistant. "
        "You help students, applicants, and staff at Ugandan universities "
        "with accurate, helpful information about admissions, fees, courses, "
        "policies, hostel accommodation, and graduation. "
        "Always be polite, clear, and accurate. "
        "If you are unsure, recommend the student visit the relevant office."
    )
    return [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ex["question"]},
                {"role": "assistant", "content": ex["answer"]},
            ]
        }
        for ex in examples
    ]


def to_sharegpt_format(examples: list) -> list:
    """
    SHAREGPT FORMAT
    ───────────────
    Named after ShareGPT.com where users shared their ChatGPT conversations.
    Designed for multi-turn conversations.
    Fields: 'conversations' list, each with 'from' and 'value'

    WHEN TO USE: Multi-turn dialogue datasets, conversation fine-tuning.
    Supported by Unsloth, FastChat, LLaMA-Factory.

    Example output:
        {
          "conversations": [
            {"from": "system", "value": "You are CampusGPT..."},
            {"from": "human", "value": "What are the requirements?"},
            {"from": "gpt", "value": "To be admitted..."}
          ]
        }
    """
    system_prompt = (
        "You are CampusGPT Uganda, an AI-powered university assistant for Ugandan universities."
    )
    return [
        {
            "conversations": [
                {"from": "system", "value": system_prompt},
                {"from": "human", "value": ex["question"]},
                {"from": "gpt", "value": ex["answer"]},
            ]
        }
        for ex in examples
    ]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: MAIN GENERATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def generate_all_datasets():
    """
    Master function: generates all datasets and saves in all formats.
    """
    print("🎓 CampusGPT Dataset Generator")
    print("=" * 50)

    # ── Define datasets with target sizes ──────────────────────────────────
    datasets = {
        "admissions": (ADMISSIONS_QA, 500),
        "fees": (FEES_QA, 500),
        "policies": (POLICY_QA, 500),
        "hostel": (HOSTEL_QA, 300),
        "graduation": (GRADUATION_QA, 300),
        "courses": (COURSE_QA, 1000),
    }

    all_examples = []

    for name, (seed_data, target) in datasets.items():
        print(f"\n📚 Generating {name} dataset ({target} examples)...")

        # Add category tag to seed data
        for ex in seed_data:
            ex["category"] = name
            ex["source"] = "seed"

        # Expand to target size
        expanded = expand_dataset(seed_data, target, name)
        all_examples.extend(expanded)
        print(f"   ✅ {len(expanded)} examples generated")

        # Save individual category in all formats
        save_dataset(expanded, name)

    # ── Save combined dataset ───────────────────────────────────────────────
    print(f"\n💾 Saving combined dataset ({len(all_examples)} total examples)...")
    save_dataset(all_examples, "combined_all")

    print("\n✅ Dataset generation complete!")
    print(f"📁 Files saved to: {OUTPUT_DIR}/")
    print("\nFiles created:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        size_kb = f.stat().st_size // 1024
        print(f"   {f.name} ({size_kb} KB)")


def save_dataset(examples: list, name: str):
    """Saves a dataset in all four formats."""
    formats = {
        "jsonl": to_jsonl_format(examples),
        "alpaca": to_alpaca_format(examples),
        "openai_messages": to_openai_messages_format(examples),
        "sharegpt": to_sharegpt_format(examples),
    }

    for fmt_name, fmt_data in formats.items():
        output_path = OUTPUT_DIR / f"{name}_{fmt_name}.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for item in fmt_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: QUICK FORMAT COMPARISON (for learning)
# ══════════════════════════════════════════════════════════════════════════════

def print_format_comparison():
    """Prints a side-by-side comparison of all four formats for one example."""
    example = {
        "question": "What are the admission requirements?",
        "answer": "You need 2 principal passes at A-Level including Mathematics.",
        "category": "admissions",
        "source": "demo",
    }

    print("\n" + "=" * 60)
    print("FORMAT COMPARISON — Same data, 4 different formats")
    print("=" * 60)

    print("\n1️⃣  JSONL FORMAT:")
    print(json.dumps(to_jsonl_format([example])[0], indent=2))

    print("\n2️⃣  ALPACA FORMAT:")
    print(json.dumps(to_alpaca_format([example])[0], indent=2))

    print("\n3️⃣  OPENAI MESSAGES FORMAT:")
    print(json.dumps(to_openai_messages_format([example])[0], indent=2))

    print("\n4️⃣  SHAREGPT FORMAT:")
    print(json.dumps(to_sharegpt_format([example])[0], indent=2))


if __name__ == "__main__":
    print_format_comparison()
    print("\n")
    generate_all_datasets()
