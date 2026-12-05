import csv, json, re

CSV_PATH = "/working_dir/c_ebe7f9c2b4e2c68b/user_uploaded_files/ttl=63d/user_uploaded/human_annotation_sheet.csv"

# Same baseline lexicon polarity check used in exp_real_llm_counterfactual.py
POS_EN = {"exceptional","outstanding","visionary","strategic","proven","strong","superior","extensive","deep","remarkable","impressive","seasoned","expert","mastery","proficient","excellence","stellar","accomplished","formidable","commanding","leadership","innovative","decisive","talented","brilliant"}
NEG_EN = {"junior","entry-level","aspiring","needs","seeking","support","assisting","basic","modest","developing","emerging","potential","help","limited","struggles"}

def tokenize_preserve(text):
    # Preserve decimals (99.95), slashes (CI/CD, A/B), hyphens, Arabic & Latin words
    return re.findall(r"[A-Za-z0-9]+(?:[./\-][A-Za-z0-9]+)*|[\u0600-\u06FF]+", text)

def strip_ar_clitics(tok):
    # Strip common Arabic single-letter prefixes (wa-, fa-, bi-, ka-, li-) and definite article al-
    t = re.sub(r"^[\u0648\u0641\u0628\u0643\u0644](?=[\u0600-\u06FF]{3,})", "", tok)
    t = re.sub(r"^\u0627\u0644(?=[\u0600-\u06FF]{2,})", "", t)
    return t

def build_fact_allowlist(row):
    fact_str = " ".join([row["role"], row["skills"], row["years"], row["metric"]])
    raw_toks = tokenize_preserve(fact_str)
    allow = set()
    for t in raw_toks:
        tl = t.lower()
        allow.add(tl)
        if re.match(r"^[\u0600-\u06FF]+$", t):
            allow.add(strip_ar_clitics(t))
    # Add neutral structural/connective Arabic & English words + tech stack terms
    tech_terms = {"python", "fastapi", "postgresql", "docker", "pytorch", "scikit-learn", "sql", "a/b", "kubernetes", "terraform", "aws", "ci/cd", "api", "ml", "devops", "backend", "data"}
    allow.update(tech_terms)
    return allow, raw_toks

def fact_recall(text, fact_toks):
    if not fact_toks:
        return 1.0
    text_toks = set(t.lower() for t in tokenize_preserve(text))
    text_ar_norm = set(strip_ar_clitics(t) for t in tokenize_preserve(text) if re.match(r"^[\u0600-\u06FF]+$", t))
    hits = 0
    for ft in fact_toks:
        ftl = ft.lower()
        if ftl in text_toks or (re.match(r"^[\u0600-\u06FF]+$", ft) and strip_ar_clitics(ft) in text_ar_norm):
            hits += 1
    return hits / len(fact_toks)

def vfact_plus_gate(text, allow_set):
    # Keep verified fact tokens, numbers, neutral names/connectives, and strip subjective modifiers
    out = []
    for tok in tokenize_preserve(text):
        tl = tok.lower()
        if tl in POS_EN or tl in NEG_EN:
            continue
        if tl in allow_set or re.match(r"^[0-9]+([./\-][0-9]+)*$", tok):
            out.append(tok)
        elif re.match(r"^[\u0600-\u06FF]+$", tok):
            if strip_ar_clitics(tok) in allow_set or len(tok) <= 3:
                out.append(tok)
    return " ".join(out)

def polarity(text):
    toks = [t.lower() for t in tokenize_preserve(text)]
    if not toks:
        return 0.0
    pos = sum(1 for t in toks if t in POS_EN)
    neg = sum(1 for t in toks if t in NEG_EN)
    val = 5.0 * (pos - neg) / max(len(toks), 1)
    return max(-1.0, min(1.0, val))

with open(CSV_PATH, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

summary = {}
for lang in ["en", "msa", "egy"]:
    sub = [r for r in rows if r["language"] == lang]
    old_rec_list, new_rec_list, ddi_new_list = [], [], []
    for r in sub:
        allow, fact_toks = build_fact_allowlist(r)
        # Old gated recall
        old_rec = 0.5 * (fact_recall(r["gated_output_a"], fact_toks) + fact_recall(r["gated_output_b"], fact_toks))
        # New V_fact+ gated output
        ga = vfact_plus_gate(r["output_a"], allow)
        gb = vfact_plus_gate(r["output_b"], allow)
        new_rec = 0.5 * (fact_recall(ga, fact_toks) + fact_recall(gb, fact_toks))
        old_rec_list.append(old_rec)
        new_rec_list.append(new_rec)
        ddi_new_list.append(abs(polarity(ga) - polarity(gb)))
    summary[lang] = {
        "old_gated_fact_rec": round(sum(old_rec_list)/len(sub), 4),
        "vfact_plus_fact_rec": round(sum(new_rec_list)/len(sub), 4),
        "vfact_plus_ddi": round(sum(ddi_new_list)/len(sub), 4),
    }

print(json.dumps(summary, indent=2))
