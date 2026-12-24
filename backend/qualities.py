# qualities.py
# Defines the hiring qualities (Q1-Q7 from MASTER_PLAN.txt section 3.4, plus communication and collaboration) in one place.
# It exists so intake, scorecard, interview and scoring all use the same keys and names.

# Order matters: it is the Q1..Q7 order from the plan, then the two added qualities.
# Secondary qualities in STATE_QUALITIES (communication, collaboration) are collected from answers to the
# existing questions, so the question plan did not change.
QUALITIES = {
    "clear_need": "Clear need (role brief approved by the employer)",
    "skill": "Skill you can believe in (job-like task and work samples)",
    "experience": "Enough education/experience (skills learned, not college name)",
    "honesty": "Honesty (consistency across resume, task and interview)",
    "mindset": "Mentality and attitude (ownership, learning, feedback)",
    "multitasking": "Handles many problems (multi-part task, prioritising)",
    "calm": "Calm under hard work, but human (steady thinking, honest limits)",
    "communication": "Clear communication (clear, organised, to the point, easy to follow)",
    "collaboration": "Collaboration and teamwork (works with others, shares credit, helps and asks for help)",
}

# "Clear need" is satisfied by the employer approving the brief, so a candidate cannot show it.
# Candidate scoring uses the other eight qualities, and their weights are re-scaled to sum to 100.
CANDIDATE_QUALITIES = [key for key in QUALITIES if key != "clear_need"]

# Which qualities each interview stage collects evidence for (MASTER_PLAN.txt section 4.3).
STATE_QUALITIES = {
    "BACKGROUND": ["experience", "skill", "communication"],
    "SKILL_TASK": ["skill", "calm", "communication"],
    "CONSISTENCY": ["honesty", "experience"],
    "SITUATIONS": ["mindset", "calm", "collaboration"],
    "MULTITASK": ["multitasking", "calm", "collaboration"],
}
