import base64, io, json, os, re
import pymupdf as fitz
import streamlit as st
from docx import Document

# — Page setup
st.set_page_config(page_title="Exam Quizzer", page_icon="📘", layout="centered")
ss = st.session_state
for k, v in {"units": [], "quiz": None, "run": 0, "done": False}.items():
    ss.setdefault(k, v)


# — Providers (all speak the OpenAI chat format): base URL, default model
PROVIDERS = {
    "NVIDIA": ("https://integrate.api.nvidia.com/v1", "z-ai/glm-5.3-flash"),
    "Gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.8-flash"),
    "OpenAI": ("https://api.openai.com/v1", ""),
    "Groq": ("https://api.groq.com/openai/v1", ""),
    "OpenRouter": ("https://openrouter.ai/api/v1", ""),
    "Custom": ("", ""),
}


def client():
    from openai import OpenAI
    if not (key and base_url):
        raise ValueError("Add the API key and base URL in the sidebar.")
    return OpenAI(api_key=key, base_url=base_url, timeout=180)


# — AI call
def ask(prompt, image=None, use_model=None):
    name = use_model or model
    if not name:
        raise ValueError("Enter a model name in the sidebar.")
    content = prompt
    if image:
        url = "data:image/png;base64," + base64.b64encode(image).decode()
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]
    r = client().chat.completions.create(model=name, messages=[{"role": "user", "content": content}])
    text = r.choices[0].message.content or ""
    # WHY: reasoning models may prepend <think> blocks. Do not remove: they break JSON parsing.
    return re.sub(r"(?s)<think>.*?</think>", "", text).strip()


def parse_json(text):
    # WHY: not every provider has a JSON mode, so cut out the outermost object. Do not use json.loads alone.
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        raise ValueError("The model did not return a valid quiz. Try again or use another model.")


# — Read notes (PDF, scanned PDF, DOCX)
def read_file(name, data, bar):
    out = []
    if name.lower().endswith(".pdf"):
        doc = fitz.open(stream=data, filetype="pdf")
        for i, page in enumerate(doc, 1):
            bar.progress(i / len(doc), f"Reading {name}, page {i} of {len(doc)}")
            text = page.get_text().strip()
            png = page.get_pixmap(dpi=130).tobytes("png")
            # WHY: under 60 characters means a scanned page. Do not remove: OCR depends on it.
            scanned = len(text) < 60
            if scanned:
                text = ask("Transcribe this page exactly. Add nothing.", png, vision_model)
            out.append(dict(file=name, loc=f"Page {i}", text=text, img=png, scanned=scanned))
    else:
        d = Document(io.BytesIO(data))
        lines = [p.text for p in d.paragraphs if p.text.strip()]
        lines += [" | ".join(c.text for c in r.cells) for t in d.tables for r in t.rows]
        chunk, n = "", 1
        for line in lines + [None]:
            if chunk and (line is None or len(chunk) > 1800):
                out.append(dict(file=name, loc=f"Section {n}", text=chunk, img=None, scanned=False))
                chunk, n = "", n + 1
            if line:
                chunk += line + "\n"
    return out


# — Generate quiz
def make_quiz(n_mcq, n_short, level):
    notes = "\n\n".join(f"[SOURCE {i}]\n{u['text']}" for i, u in enumerate(ss.units))
    if len(notes) > 150000:
        st.warning("Notes are long. Only the first part was used.")
    q = parse_json(ask(f"""Write an exam quiz using ONLY these notes. Level: {level}.
{n_mcq} MCQs and {n_short} short answer questions.
"source" is the SOURCE number. "quote" is copied word for word from that source.
JSON: {{"mcq":[{{"q":"","options":["","","",""],"answer":0,"why":"","source":0,"quote":""}}],
"short":[{{"q":"","model":"","source":0,"quote":""}}]}}

{notes[:150000]}"""))
    # WHY: model output is untrusted. Do not skip: one bad index crashes the live demo.
    ok = lambda x: isinstance(x.get("source"), int) and 0 <= x["source"] < len(ss.units)
    q["mcq"] = [m for m in q.get("mcq", []) if ok(m) and len(m.get("options", [])) == 4 and m.get("answer") in range(4)]
    q["short"] = [s for s in q.get("short", []) if ok(s)]
    return q


# — Citation check
def found(quote, text):
    norm = lambda s: re.sub(r"\W+", "", s.lower())
    # PURPOSE: proves the quote exists in the source. Do not replace with trust in the model.
    return bool(norm(quote)) and norm(quote) in norm(text)


def proof(item):
    u = ss.units[item["source"]]
    good = found(item["quote"], u["text"])
    with st.expander(f"{'✅' if good else '⚠️'} Source: {u['file']}, {u['loc']}"):
        st.markdown(f"> {item['quote']}")
        if not good:
            st.warning("This quote was not found in the notes. Check the question before using it.")
        elif u["scanned"]:
            st.caption("Matched against the OCR text. Compare with the page image below.")
        if u["img"]:
            st.image(u["img"])


# — Offline sample (prepared questions, no AI call)
def load_sample():
    text = ("Deadlock can arise only if four conditions hold simultaneously: mutual exclusion, "
            "hold and wait, no preemption and circular wait.\n\nThe Banker's algorithm avoids deadlock "
            "by granting a request only if the system remains in a safe state.")
    doc = fitz.open()
    doc.new_page(width=420, height=300).insert_textbox(fitz.Rect(30, 30, 390, 270), text, fontsize=13)
    png = doc[0].get_pixmap(dpi=130).tobytes("png")
    ss.units = [dict(file="Sample_OS_notes.pdf", loc="Page 1", text=text, img=png, scanned=False)]
    ss.quiz = {"mcq": [
        dict(q="Which is NOT a necessary condition for deadlock?",
             options=["Mutual exclusion", "Preemption", "Hold and wait", "Circular wait"], answer=1,
             why="The condition is no preemption.", source=0,
             quote="hold and wait, no preemption and circular wait"),
        dict(q="When does the Banker's algorithm grant a request?",
             options=["When the CPU is idle", "In arrival order", "If the state stays safe", "Always"],
             answer=2, why="It avoids unsafe states.", source=0,
             quote="granting a request only if the system remains in a safe state")],
        "short": [dict(q="State the four conditions for deadlock.", source=0,
             model="Mutual exclusion, hold and wait, no preemption, circular wait.",
             quote="four conditions hold simultaneously")]}
    ss.run += 1
    ss.done = False


# — Question paper export
def paper(quiz, with_key):
    d = Document()
    d.add_heading("Answer Key" if with_key else "Question Paper", 0)
    for i, m in enumerate(quiz["mcq"], 1):
        d.add_paragraph(f"{i}. {m['q']}")
        for letter, o in zip("ABCD", m["options"]):
            d.add_paragraph(f"    {letter}) {o}")
        if with_key:
            d.add_paragraph(f"Answer: {'ABCD'[m['answer']]}. {cite(m)}")
    for i, s in enumerate(quiz["short"], len(quiz["mcq"]) + 1):
        d.add_paragraph(f"{i}. {s['q']}")
        d.add_paragraph(f"Model answer: {s['model']} {cite(s)}" if with_key else "\n\n\n")
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def cite(x):
    u = ss.units[x["source"]]
    flag = "" if found(x["quote"], u["text"]) else " [UNVERIFIED]"
    return f"(Source: {u['file']}, {u['loc']}){flag}"


# — Sidebar
with st.sidebar:
    provider = st.selectbox("Provider", list(PROVIDERS))
    url, default = PROVIDERS[provider]
    # PURPOSE: widget keys include the provider so one key is never sent to another. Do not merge.
    base_url = st.text_input("Base URL", url, key=f"url_{provider}")
    key = st.text_input("API key", os.getenv(f"{provider.upper()}_API_KEY", ""), type="password", key=f"key_{provider}")
    model = st.text_input("Model", default, key=f"model_{provider}")
    vision_model = st.text_input("Model for scanned pages", default, key=f"vision_{provider}",
                                 help="Must accept images. Leave empty to use the model above.")
    if st.button("Test connection", width="stretch"):
        try:
            ask("Reply with OK")
            st.success("Connected.")
        except Exception as e:
            st.error(str(e))
    if st.button("List models", width="stretch"):
        try:
            st.code("\n".join(sorted(m.id for m in client().models.list())), height=200)
        except Exception as e:
            st.error(str(e))
    n_mcq = st.slider("MCQs", 1, 15, 5)
    n_short = st.slider("Short answers", 0, 6, 2)
    level = st.selectbox("Level", ["Basic", "University exam", "Challenging"], 1)

# — Upload
st.title("Exam Quizzer")
st.write("Turn your notes into a quiz where every answer points back to its page.")
files = st.file_uploader("Notes (PDF or DOCX)", ["pdf", "docx"], accept_multiple_files=True)
a, b = st.columns(2)
if a.button("Create quiz", type="primary", disabled=not files, width="stretch"):
    try:
        bar = st.progress(0.0)
        units = [u for f in files for u in read_file(f.name, f.getvalue(), bar)]
        if not any(u["text"].strip() for u in units):
            raise ValueError("No readable text in these files.")
        ss.units, ss.quiz = units, None
        with st.spinner("Writing questions"):
            ss.quiz = make_quiz(n_mcq, n_short, level)
        ss.run, ss.done = ss.run + 1, False
        bar.empty()
    except Exception as e:
        st.error(f"Could not create the quiz. {e}")
b.button("Try offline sample", on_click=load_sample, width="stretch")

# — Quiz, score, proof, export
quiz = ss.quiz
if quiz:
    take, export = st.tabs(["Take quiz", "Download paper"])
    with take:
        score = 0
        for i, m in enumerate(quiz["mcq"]):
            st.markdown(f"**{i + 1}. {m['q']}**")
            pick = st.radio(f"Question {i + 1}", range(4), format_func=lambda j: m["options"][j],
                            index=None, key=f"m{ss.run}_{i}", label_visibility="collapsed")
            if ss.done:
                score += pick == m["answer"]
                box = st.success if pick == m["answer"] else st.error
                box(f"Answer: {m['options'][m['answer']]}. {m['why']}")
                proof(m)
        if quiz["mcq"]:
            if st.button("Check answers", type="primary") and not ss.done:
                ss.done = True
                st.rerun()
            if ss.done:
                st.subheader(f"Score: {score} of {len(quiz['mcq'])}")
        for i, s in enumerate(quiz["short"]):
            st.markdown(f"**{len(quiz['mcq']) + i + 1}. {s['q']}**")
            ans = st.text_area("Your answer", key=f"s{ss.run}_{i}")
            if st.button("Grade answer", key=f"g{ss.run}_{i}", disabled=not ans.strip()):
                st.markdown(f"**Model answer:** {s['model']}")
                if key:
                    try:
                        st.info(ask(f"Mark out of 10 with two lines of feedback.\nQuestion: {s['q']}\n"
                                    f"Model: {s['model']}\nStudent: {ans}"))
                    except Exception as e:
                        st.error(f"Grading failed. {e}")
                proof(s)
    with export:
        st.download_button("Question paper (.docx)", paper(quiz, False), "question_paper.docx")
        st.download_button("Answer key with sources (.docx)", paper(quiz, True), "answer_key.docx")