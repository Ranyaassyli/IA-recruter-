import math, re, unicodedata, json, tempfile, os, warnings
import pdfplumber
import streamlit as st
from groq import Groq

import os
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def extract_json_from_text(text):
    """Extract JSON from text that may contain markdown or other formatting."""
    text = re.sub(r'```(?:json)?\s*', '', text)
    text = re.sub(r'```\s*$', '', text)
    text = text.strip()
    text = re.sub(r':\s*X\b', ': 0', text)
    text = re.sub(r':\s*x\b', ': 0', text)
    json_pattern = r'\{[^{}]*\{[^{}]*\}[^{}]*\}|\{[^{}]*\}'
    matches = re.findall(json_pattern, text, re.DOTALL)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    simple_pattern = r'\{.*\}'
    matches = re.findall(simple_pattern, text, re.DOTALL)
    for match in matches:
        try:
            if match.count('{') > match.count('}'):
                match += '}' * (match.count('{') - match.count('}'))
            elif match.count('}') > match.count('{'):
                match = match.rstrip('}')
                match += '}'
            if match.count('[') > match.count(']'):
                match += ']' * (match.count('[') - match.count(']'))
            elif match.count(']') > match.count('['):
                match = match.rstrip(']')
                match += ']'
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        preview = text[:200] + "..." if len(text) > 200 else text
        raise ValueError(f"Could not extract valid JSON from response. Raw response preview: {preview}")


KNOWLEDGE_BASE = [
    {"id":1,"cat":"tech","weight":1.4,"tags":["python","machine learning","tensorflow","pytorch","scikit","ml","ia","deep learning","données","modèle","neural"],"content":"Compétences techniques : Python avancé, ML (scikit-learn, TensorFlow, PyTorch), traitement de données massives, SQL, APIs REST."},
    {"id":2,"cat":"experience","weight":1.3,"tags":["expérience","ans","senior","junior","projet","production","déployé","livré","startup","entreprise"],"content":"Expérience : minimum 3 ans en data science/ML engineering avec modèles déployés en production."},
    {"id":3,"cat":"formation","weight":1.0,"tags":["master","ingénieur","doctorat","université","école","diplôme","cursus","polytechnique"],"content":"Formation : Master 2 ou Ingénieur en Informatique, Mathématiques, Statistiques."},
    {"id":4,"cat":"mlops","weight":1.2,"tags":["git","docker","aws","gcp","azure","kubernetes","mlflow","dvc","airflow","sagemaker","cicd"],"content":"MLOps : Git, Docker/Kubernetes, cloud (AWS/GCP/Azure), MLflow, pipelines CI/CD."},
    {"id":5,"cat":"soft_skills","weight":1.0,"tags":["communication","équipe","autonome","leadership","agile","scrum","métier","vulgarisation"],"content":"Soft skills : communication, vulgarisation, travail agile, autonomie, proactivité."},
    {"id":6,"cat":"nlp_llm","weight":1.1,"tags":["nlp","vision","recommandation","llm","transformers","bert","gpt","rag","langchain","fine-tuning"],"content":"Spécialités : NLP (BERT/LLM, RAG, LangChain), vision par ordinateur, systèmes de recommandation."},
    {"id":7,"cat":"langues","weight":0.7,"tags":["anglais","français","arabe","langue","bilingue","international"],"content":"Langues : maîtrise professionnelle français + anglais technique."},
]

POSITIONS = [
    {"id":"ds","title":"Data Scientist","icon":"🧪","skills":["Python","ML","Statistics","SQL","Visualization"]},
    {"id":"mle","title":"ML Engineer","icon":"⚙️","skills":["Python","TensorFlow","PyTorch","MLOps","Docker","APIs"]},
    {"id":"mlops","title":"MLOps Engineer","icon":"🔧","skills":["Docker","Kubernetes","AWS","MLflow","CI/CD","Airflow"]},
    {"id":"nlp","title":"NLP / LLM Engineer","icon":"🧠","skills":["NLP","LLM","RAG","LangChain","Transformers","BERT"]},
]


def vector_search(query, top_k=4):
    q = unicodedata.normalize("NFD", query).encode("ascii","ignore").decode().lower()
    words = [w for w in re.split(r"[\s,;.()\-]+", q) if len(w) > 2]
    results = []
    for doc in KNOWLEDGE_BASE:
        hits = sum(1 for t in doc["tags"] if any(
            w in unicodedata.normalize("NFD",t).encode("ascii","ignore").decode().lower() for w in words))
        sim = (hits / math.sqrt(len(doc["tags"]))) * doc["weight"]
        if sim > 0:
            results.append({**doc, "similarity": sim})
    return sorted(results, key=lambda x: x["similarity"], reverse=True)[:top_k]


def extract_cv(file):
    text = ""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.read()); path = tmp.name
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Could not get FontBBox")
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    try:
                        t = page.extract_text()
                        if not t:
                            t = page.extract_text_simple()
                        if t: text += t + "\n"
                    except Exception as e:
                        continue
    finally:
        os.remove(path)
    return text.strip()


def llm(messages, temperature=0.3):
    r = client.chat.completions.create(
        model="llama-3.3-70b-versatile", messages=messages, temperature=temperature)
    return r.choices[0].message.content


def analyze_cv(text):
    raw = llm([
        {"role":"system","content":"Tu es un expert RH. Retourne UNIQUEMENT un objet JSON valide et complet, sans texte supplémentaire, sans markdown."},
        {"role":"user","content":f"""Analyse ce CV et retourne exactement ce JSON complet :
{{"nom":"...","titre_actuel":"...","annees_experience":5,"niveau":"Junior|Mid|Senior|Lead","competences":["c1","c2"],"formation":"...","points_forts":["p1","p2"],"score_global":75,"resume":"..."}}
CV:\n{text[:3500]}"""}
    ], temperature=0.2)
    return extract_json_from_text(raw)


def match_positions(analysis):
    skills = set(s.lower() for s in analysis.get("competences", []))
    scored = []
    for pos in POSITIONS:
        req = set(s.lower() for s in pos["skills"])
        overlap = len(skills & req)
        # Real percentage: no artificial bonus added
        score = min(100, int((overlap / len(req)) * 100))
        reason = f"{overlap}/{len(req)} compétences clés détectées."
        scored.append({**pos, "score": score, "reason": reason})
    return sorted(scored, key=lambda x: x["score"], reverse=True)


def get_interview_question(position, analysis, history):
    ctx = json.dumps({"position": position["title"], "skills": analysis.get("competences",[]), "level": analysis.get("niveau","")})
    hist_text = "\n".join(f"Q: {h['q']}\nR: {h['a']}" for h in history)
    prompt = f"""Tu es un interviewer technique senior. Contexte candidat: {ctx}
Historique: {hist_text if hist_text else 'Aucun'}
Génère la prochaine question d'entretien (question {len(history)+1}/6). Sois précis, adapte-toi aux réponses précédentes.
Réponds UNIQUEMENT avec la question, sans préambule."""
    return llm([{"role":"system","content":"Tu es un interviewer expert."},{"role":"user","content":prompt}])


def evaluate_interview(position, analysis, history):
    if all(h['a'] == "(Passé)" for h in history):
        return {
            "score_global": 0,
            "categories": {
                "technique": 0,
                "communication": 0,
                "problem_solving": 0,
                "role_fit": 0
            },
            "points_forts": [],
            "axes_amelioration": ["Aucune réponse fournie aux questions"],
            "recommandation": "Ne pas retenir",
            "commentaire": "Le candidat n'a répondu à aucune question de l'entretien."
        }
    hist_text = "\n".join(f"Q{i+1}: {h['q']}\nR: {h['a']}" for i,h in enumerate(history))
    raw = llm([
        {"role":"system","content":"Tu es un expert RH. Retourne UNIQUEMENT un objet JSON valide et complet, sans texte supplémentaire."},
        {"role":"user","content":f"""Évalue cet entretien pour le poste {position['title']}.
Si le candidat n'a pas répondu aux questions (réponses "(Passé)"), donne un score de 0.
Sinon, évalue normalement la qualité des réponses.
Retourne exactement ce JSON complet :
{{"score_global":0,"categories":{{"technique":0,"communication":0,"problem_solving":0,"role_fit":0}},"points_forts":[],"axes_amelioration":[""],"recommandation":"Ne pas retenir","commentaire":"..."}}
Entretien:\n{hist_text}"""}
    ], temperature=0.2)
    return extract_json_from_text(raw)


def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0f1117; color: #e2e8f0; }
.stage-badge {
    display:inline-block; background:linear-gradient(135deg,#6366f1,#8b5cf6);
    color:white; padding:4px 14px; border-radius:20px; font-size:12px;
    font-weight:600; letter-spacing:.5px; margin-bottom:8px;
}
.card {
    background:linear-gradient(145deg,#1e2130,#252a3d);
    border:1px solid #2d3454; border-radius:16px; padding:24px;
    margin:12px 0; box-shadow:0 4px 24px rgba(0,0,0,.4);
}
.metric-box {
    background:#1a1f2e; border:1px solid #2d3454; border-radius:12px;
    padding:16px; text-align:center;
}
.metric-box .val { font-size:28px; font-weight:700; color:#6366f1; }
.metric-box .lbl { font-size:12px; color:#94a3b8; margin-top:4px; }
.pos-card {
    background:#1a1f2e; border:2px solid #2d3454; border-radius:14px;
    padding:20px; cursor:pointer; transition:all .2s; margin:8px 0;
}
.pos-card:hover, .pos-card.selected { border-color:#6366f1; background:#1e2340; }
.score-ring-wrap { text-align:center; padding:20px; }
.score-num { font-size:64px; font-weight:800; background:linear-gradient(135deg,#6366f1,#a78bfa); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.prog-bar-bg { background:#1a1f2e; border-radius:999px; height:10px; margin:6px 0; }
.prog-bar { height:10px; border-radius:999px; background:linear-gradient(90deg,#6366f1,#a78bfa); }
.chat-user { background:#2d3454; border-radius:12px 12px 2px 12px; padding:12px 16px; margin:6px 0; }
.chat-ai { background:#1e2340; border:1px solid #2d3454; border-radius:12px 12px 12px 2px; padding:12px 16px; margin:6px 0; }
.rec-badge { display:inline-block; padding:6px 20px; border-radius:999px; font-weight:700; font-size:14px; }
.rec-green { background:#065f46; color:#6ee7b7; }
.rec-yellow { background:#78350f; color:#fcd34d; }
.rec-red { background:#7f1d1d; color:#fca5a5; }
.stButton>button {
    background:linear-gradient(135deg,#6366f1,#8b5cf6); color:white;
    border:none; border-radius:10px; padding:10px 24px;
    font-weight:600; font-size:14px; transition:all .2s;
}
.stButton>button:hover { transform:translateY(-1px); box-shadow:0 6px 20px rgba(99,102,241,.4); }
.stTextInput>div>div>input, .stTextArea textarea {
    background:#1a1f2e; border:1px solid #2d3454; color:#e2e8f0;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)


def init():
    defaults = dict(stage=1, cv_text="", analysis=None, positions=[], selected_pos=None,
                    interview_history=[], current_q="", evaluation=None, q_count=0)
    for k,v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def stage1():
    st.markdown('<div class="stage-badge">ÉTAPE 1 — UPLOAD CV</div>', unsafe_allow_html=True)
    st.markdown("## 📄 Déposez votre CV")
    st.markdown("Uploadez votre CV en PDF. L'IA extraira et analysera vos compétences automatiquement.")
    f = st.file_uploader("", type=["pdf"], label_visibility="collapsed")
    if f:
        st.markdown(f'<div class="card">✅ <b>{f.name}</b> reçu ({f.size//1024} KB)</div>', unsafe_allow_html=True)
        if st.button("🚀 Analyser mon CV", key="btn_analyze"):
            with st.spinner("Extraction du texte..."):
                st.session_state.cv_text = extract_cv(f)
            if not st.session_state.cv_text:
                st.error("❌ Impossible d'extraire le texte du PDF. Le document pourrait être scanné, contenir des images, ou avoir des polices non standard. Essayez avec un PDF texte natif.")
                return
            with st.spinner("Analyse IA en cours..."):
                try:
                    st.session_state.analysis = analyze_cv(st.session_state.cv_text)
                    st.session_state.positions = match_positions(st.session_state.analysis)
                    st.session_state.stage = 2
                    st.rerun()
                except Exception as e:
                    st.error(f"Erreur API : {e}")


def stage2():
    a = st.session_state.analysis
    st.markdown('<div class="stage-badge">ÉTAPE 2 — PROFIL CANDIDAT</div>', unsafe_allow_html=True)
    st.markdown(f"## 👤 {a.get('nom','—')}")
    c1,c2,c3,c4 = st.columns(4)
    for col, label, val in zip([c1,c2,c3,c4],
        ["Titre","Niveau","Expérience","Score"],
        [a.get("titre_actuel","—"), a.get("niveau","—"), f"{a.get('annees_experience',0)} ans", f"{a.get('score_global',0)}/100"]):
        col.markdown(f'<div class="metric-box"><div class="val">{val}</div><div class="lbl">{label}</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"**📚 Formation :** {a.get('formation','—')}")
    st.markdown(f"**💬 Résumé :** {a.get('resume','—')}")
    st.markdown("**🛠 Compétences :**")
    skills_html = " ".join(f'<span style="background:#1e2340;border:1px solid #6366f1;border-radius:999px;padding:3px 12px;font-size:13px;margin:3px;display:inline-block">{s}</span>' for s in a.get("competences",[]))
    st.markdown(skills_html, unsafe_allow_html=True)
    st.markdown("**⭐ Points forts :**")
    for p in a.get("points_forts",[]): st.markdown(f"- {p}")
    st.markdown('</div>', unsafe_allow_html=True)
    if st.button("➡️ Voir les postes suggérés"):
        st.session_state.stage = 3
        st.rerun()


def stage3():
    st.markdown('<div class="stage-badge">ÉTAPE 3 — SÉLECTION DU POSTE</div>', unsafe_allow_html=True)
    st.markdown("## 🎯 Postes recommandés")
    st.markdown("Choisissez le poste pour lequel vous souhaitez passer l'entretien.")
    for pos in st.session_state.positions:
        score_color = "#6ee7b7" if pos["score"] >= 70 else "#fcd34d" if pos["score"] >= 40 else "#fca5a5"
        col1, col2 = st.columns([4,1])
        with col1:
            st.markdown(f"""<div class="pos-card">
<div style="font-size:20px;font-weight:700">{pos['icon']} {pos['title']}</div>
<div style="color:#94a3b8;font-size:13px;margin:6px 0">{pos['reason']}</div>
<div style="font-size:12px;color:#64748b">{' · '.join(pos['skills'])}</div>
</div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-box" style="margin-top:8px"><div class="val" style="color:{score_color}">{pos["score"]}%</div><div class="lbl">match</div></div>', unsafe_allow_html=True)
        if st.button(f"Choisir ce poste", key=f"pos_{pos['id']}"):
            st.session_state.selected_pos = pos
            q = get_interview_question(pos, st.session_state.analysis, [])
            st.session_state.current_q = q
            st.session_state.interview_history = []
            st.session_state.q_count = 0
            st.session_state.stage = 4
            st.rerun()


def stage4():
    pos = st.session_state.selected_pos
    hist = st.session_state.interview_history
    q_num = len(hist) + 1
    st.markdown('<div class="stage-badge">ÉTAPE 4 — ENTRETIEN IA</div>', unsafe_allow_html=True)
    st.markdown(f"## 🎤 Entretien — {pos['icon']} {pos['title']}")
    progress = len(hist) / 6
    st.progress(progress, text=f"Question {q_num}/6")
    for h in hist:
        st.markdown(f'<div class="chat-ai">🤖 <b>Interviewer :</b> {h["q"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="chat-user">👤 <b>Vous :</b> {h["a"]}</div>', unsafe_allow_html=True)
    if st.session_state.current_q:
        st.markdown(f'<div class="chat-ai">🤖 <b>Interviewer :</b> {st.session_state.current_q}</div>', unsafe_allow_html=True)
    answer = st.text_area("Votre réponse :", key=f"ans_{q_num}", height=120, placeholder="Tapez votre réponse ici...")
    c1, c2 = st.columns([3,1])
    with c1:
        if st.button("📨 Soumettre la réponse", key="submit_ans"):
            if not answer.strip():
                st.warning("Veuillez entrer une réponse.")
                return
            hist.append({"q": st.session_state.current_q, "a": answer.strip()})
            st.session_state.interview_history = hist
            if len(hist) >= 6:
                with st.spinner("Évaluation en cours..."):
                    st.session_state.evaluation = evaluate_interview(pos, st.session_state.analysis, hist)
                st.session_state.stage = 5
                st.rerun()
            else:
                with st.spinner("Question suivante..."):
                    st.session_state.current_q = get_interview_question(pos, st.session_state.analysis, hist)
                st.rerun()
    with c2:
        if st.button("⏭ Passer", key="skip_ans"):
            hist.append({"q": st.session_state.current_q, "a": "(Passé)"})
            st.session_state.interview_history = hist
            if len(hist) >= 6:
                with st.spinner("Évaluation..."):
                    st.session_state.evaluation = evaluate_interview(pos, st.session_state.analysis, hist)
                st.session_state.stage = 5
                st.rerun()
            else:
                st.session_state.current_q = get_interview_question(pos, st.session_state.analysis, hist)
                st.rerun()


def stage5():
    ev = st.session_state.evaluation
    pos = st.session_state.selected_pos
    score = ev.get("score_global", 0)
    rec = ev.get("recommandation","—")
    rec_class = "rec-green" if "Recruter" in rec else "rec-yellow" if "considérer" in rec else "rec-red"

    st.markdown('<div class="stage-badge">ÉTAPE 5 — RÉSULTATS</div>', unsafe_allow_html=True)
    st.markdown(f"## 📊 Résultats de l'entretien — {pos['icon']} {pos['title']}")

    st.markdown(f"""<div class="score-ring-wrap card">
<div style="font-size:14px;color:#94a3b8;margin-bottom:8px">Score global</div>
<div class="score-num">{score}</div>
<div style="font-size:14px;color:#94a3b8">/100</div>
<div style="margin-top:12px"><span class="rec-badge {rec_class}">{rec}</span></div>
</div>""", unsafe_allow_html=True)

    cats = ev.get("categories", {})
    labels = {"technique":"⚙️ Technique","communication":"💬 Communication","problem_solving":"🧩 Problem Solving","role_fit":"🎯 Role Fit"}
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### Détail par catégorie")
    for k, label in labels.items():
        v = cats.get(k, 0)
        st.markdown(f"**{label}** — {v}/100")
        st.markdown(f'<div class="prog-bar-bg"><div class="prog-bar" style="width:{v}%"></div></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### ✅ Points forts")
        for p in ev.get("points_forts",[]): st.markdown(f"- {p}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📈 Axes d'amélioration")
        for a in ev.get("axes_amelioration",[]): st.markdown(f"- {a}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="card">💬 <b>Commentaire RH :</b> {ev.get("commentaire","—")}</div>', unsafe_allow_html=True)

    with st.expander("📋 Historique de l'entretien"):
        for i,h in enumerate(st.session_state.interview_history):
            st.markdown(f"**Q{i+1}:** {h['q']}")
            st.markdown(f"> {h['a']}")

    if st.button("🔄 Recommencer un nouvel entretien"):
        for k in ["stage","cv_text","analysis","positions","selected_pos","interview_history","current_q","evaluation","q_count"]:
            del st.session_state[k]
        st.rerun()


def main():
    st.set_page_config(page_title="AI Interview Agent", page_icon="🎤", layout="centered")
    inject_css()
    init()
    with st.sidebar:
        st.markdown("## 🎤 AI Interview Agent")
        stages = ["📄 Upload CV","👤 Profil","🎯 Postes","💬 Entretien","📊 Résultats"]
        for i, s in enumerate(stages, 1):
            active = "→ " if st.session_state.stage == i else "  "
            color = "#6366f1" if st.session_state.stage == i else "#475569"
            st.markdown(f'<div style="color:{color};padding:4px 0;font-size:14px">{active}{s}</div>', unsafe_allow_html=True)
    stage_map = {1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5}
    stage_map[st.session_state.stage]()


if __name__ == "__main__":
    main()