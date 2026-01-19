from flask import Flask, request, render_template_string
import torch
import re
import torch.nn.functional as F

DATA = torch.load("search_data.pt", map_location="cpu")

word2index = DATA["word2index"]
UNK_ID = DATA["UNK_ID"]
contexts_text = DATA["contexts_text"]
MODELS = DATA["models"]

app = Flask(__name__)

TEMPLATE = """
<!doctype html>
<html>
<head>
<title>NLP Context Search</title>
<style>
body {
    font-family: Arial, sans-serif;
    background: #f4f6f8;
    padding: 40px;
}

.container {
    max-width: 900px;
    margin: auto;
    background: white;
    padding: 30px;
    border-radius: 12px;
    box-shadow: 0 0 15px rgba(0,0,0,0.1);
}

h2 {
    text-align: center;
    margin-bottom: 25px;
}

form {
    display: flex;
    gap: 10px;
    margin-bottom: 25px;
}

input[type=text] {
    flex: 1;
    padding: 10px;
    font-size: 16px;
}

select, button {
    padding: 10px;
    font-size: 16px;
}

button {
    background: #007bff;
    color: white;
    border: none;
    cursor: pointer;
    border-radius: 6px;
}

button:hover {
    background: #0056b3;
}

.result {
    border-bottom: 1px solid #ddd;
    padding: 10px 0;
}

.score {
    color: #555;
    font-size: 14px;
}
</style>
</head>

<body>
<div class="container">

<h2>Search Similar Context (Dot Product)</h2>

<form method="GET">
<input name="q" value="{{q}}" placeholder="Enter your query..." />

<select name="m">
<option value="skipgram" {% if m=='skipgram' %}selected{% endif %}>Skipgram</option>
<option value="neg" {% if m=='neg' %}selected{% endif %}>Skipgram (NEG)</option>
<option value="glove" {% if m=='glove' %}selected{% endif %}>GloVe</option>
</select>

<button type="submit">Search</button>
</form>

{% if results %}
<h3>Top 10 Results</h3>

{% for s,t in results %}
<div class="result">
<div class="score">Score: {{ "%.3f"|format(s) }}</div>
<div>{{t}}</div>
</div>
{% endfor %}

{% endif %}

</div>
</body>
</html>
"""

def tokenize(q):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", q.lower())

def query_to_vec(query, Wn):
    toks = tokenize(query)
    if not toks:
        return None
    ids = [word2index.get(w, UNK_ID) for w in toks]
    v = Wn[ids].mean(dim=0)
    return F.normalize(v, p=2, dim=0)

def search(query, model_key, k=10):
    Wn = MODELS[model_key]["Wn"]
    context_vecs = MODELS[model_key]["context_vecs"]

    qv = query_to_vec(query, Wn)
    if qv is None:
        return []

    scores = torch.mv(context_vecs, qv)
    vals, idxs = torch.topk(scores, k)

    results = []
    for s, i in zip(vals.tolist(), idxs.tolist()):
        results.append((s, contexts_text[i]))
    return results

@app.route("/")
def home():
    q = request.args.get("q","")
    m = request.args.get("m","neg")

    results = []
    if q:
        results = search(q, m, 10)

    return render_template_string(TEMPLATE, q=q, m=m, results=results)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)

