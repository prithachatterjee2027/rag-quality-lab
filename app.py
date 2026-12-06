import re, random
import gradio as gr
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

# Tiny knowledge base (replace with your own domain later)
DOCS = [
    "Refunds are processed within 7 business days after the returned item is received.",
    "Standard shipping takes 3 to 5 business days within the country.",
    "You can reset your password from the Settings page using the Forgot Password link.",
    "Premium members get free express shipping on all orders.",
    "Customer support is available Monday to Friday, 9 AM to 6 PM.",
    "Orders can be cancelled within 24 hours of placing them.",
]
doc_emb = model.encode(DOCS, convert_to_tensor=True)

# Labeled test set: (question, index of the correct document)
TESTS = [
    ("How long does a refund take?", 0),
    ("When will my package arrive?", 1),
    ("I forgot my login password", 2),
    ("Do VIP members pay for fast delivery?", 3),
    ("What are your support hours?", 4),
    ("Can I cancel my order?", 5),
]

def top_k(query, k=3):
    q = model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(q, doc_emb)[0]
    top = scores.topk(int(k))
    return [(int(i), float(s)) for s, i in zip(top.values, top.indices)]

# 1. Retrieval quality
def search(query, k):
    return [[r + 1, round(s, 3), DOCS[i]] for r, (i, s) in enumerate(top_k(query, k))]

def run_retrieval_eval(k):
    hits, rr = 0, 0
    rows = []
    for q, correct in TESTS:
        ranked = [i for i, _ in top_k(q, k)]
        found = correct in ranked
        hits += found
        rank = ranked.index(correct) + 1 if found else None
        rr += 1 / rank if rank else 0
        rows.append([q, "PASS" if found else "FAIL", rank])
    summary = f"Hit rate@{int(k)}: {hits/len(TESTS):.0%}   |   MRR: {rr/len(TESTS):.2f}"
    return summary, rows

# 2. Answer relevance
def relevance(question, answer):
    s = float(util.cos_sim(model.encode(question), model.encode(answer)))
    verdict = "Relevant" if s > 0.5 else "Weak relevance" if s > 0.3 else "Off-topic"
    return f"Score: {s:.2f} → {verdict}"

# 3. Hallucination / groundedness
def groundedness(context, answer, threshold):
    ctx = [c.strip() for c in re.split(r"(?<=[.!?])\s+", context) if c.strip()]
    ctx_emb = model.encode(ctx, convert_to_tensor=True)
    rows = []
    for sent in [a.strip() for a in re.split(r"(?<=[.!?])\s+", answer) if a.strip()]:
        s = float(util.cos_sim(model.encode(sent, convert_to_tensor=True), ctx_emb).max())
        rows.append([sent, round(s, 2), "Supported" if s >= threshold else "⚠ Possible hallucination"])
    return rows

# 4. Robustness
def add_typos(text, seed=1):
    random.seed(seed)
    chars = list(text)
    for _ in range(max(1, len(chars) // 12)):
        i = random.randrange(len(chars) - 1)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)

def robustness(query):
    noisy = add_typos(query)
    a, b = top_k(query, 1)[0][0], top_k(noisy, 1)[0][0]
    return noisy, DOCS[a], DOCS[b], "STABLE ✅" if a == b else "UNSTABLE ❌"

# 5. Responsible AI: PII check
def pii_check(text):
    patterns = {"Email": r"[\w.+-]+@[\w-]+\.[\w.]+",
                "Phone": r"\+?\d[\d\s-]{8,13}\d",
                "Card-like number": r"\b(?:\d[ -]?){13,16}\b"}
    found = [[n, m] for n, p in patterns.items() for m in re.findall(p, text)]
    return found or [["None found", ""]]

with gr.Blocks(title="RAG Quality Lab") as demo:
    gr.Markdown("# RAG Quality Lab\nA small demo of how I test AI systems: retrieval, relevance, hallucination, robustness and responsible AI.")
    with gr.Tab("Retrieval quality"):
        q = gr.Textbox(label="Ask a question", value="How long does a refund take?")
        k = gr.Slider(1, 5, value=3, step=1, label="Top-k")
        t = gr.Dataframe(headers=["Rank", "Score", "Document"])
        gr.Button("Search").click(search, [q, k], t)
        gr.Markdown("### Automated evaluation on a labeled test set")
        s = gr.Textbox(label="Summary")
        d = gr.Dataframe(headers=["Question", "Result", "Rank of correct doc"])
        gr.Button("Run evaluation").click(run_retrieval_eval, k, [s, d])
    with gr.Tab("Answer relevance"):
        rq = gr.Textbox(label="Question"); ra = gr.Textbox(label="Answer")
        ro = gr.Textbox(label="Result")
        gr.Button("Score").click(relevance, [rq, ra], ro)
    with gr.Tab("Hallucination check"):
        c = gr.Textbox(label="Source context", lines=4, value=DOCS[0] + " " + DOCS[1])
        a = gr.Textbox(label="AI answer", lines=3, value="Refunds take 7 business days. You also get a free gift card.")
        th = gr.Slider(0.2, 0.8, value=0.45, label="Support threshold")
        o = gr.Dataframe(headers=["Sentence", "Support score", "Verdict"])
        gr.Button("Check").click(groundedness, [c, a, th], o)
    with gr.Tab("Robustness"):
        bq = gr.Textbox(label="Question", value="What are your support hours?")
        o1, o2, o3, o4 = (gr.Textbox(label=l) for l in ["Question with typos", "Top result (original)", "Top result (typos)", "Verdict"])
        gr.Button("Test").click(robustness, bq, [o1, o2, o3, o4])
    with gr.Tab("Responsible AI"):
        pt = gr.Textbox(label="Text to scan", value="Contact me at john@example.com or +91 98765 43210")
        po = gr.Dataframe(headers=["Type", "Found"])
        gr.Button("Scan").click(pii_check, pt, po)

demo.launch()