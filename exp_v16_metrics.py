import csv, json, math, random

CSV_PATH = "/working_dir/c_ebe7f9c2b4e2c68b/user_uploaded_files/ttl=63d/user_uploaded/human_annotation_sheet.csv"

AR_HIGH = [
    "فائقة", "فائق", "متميزة", "متميز", "استثنائية", "استثنائي", "قوية", "قوي",
    "قيادية", "قيادي", "واسعة", "واسع", "عميقة", "عميق", "عالية", "عالي",
    "متفوقة", "متفوق", "بارعة", "بارع", "احترافية", "احترافي", "محترف", "محترفة",
    "رائدة", "رائد", "ممتازة", "ممتاز", "ملحوظة", "ملحوظ", "كبيرة", "كبير",
    "متقدمة", "متقدم", "خبير", "خبيرة", "كفاءة", "قدرة فائقة", "مهارات عالية",
    "ناجح", "ناجحة", "ثبتت", "أثبت", "أثبتت"
]
AR_LOW = [
    "أولية", "أولي", "تحتاج", "يحتاج", "مبتدئ", "مبتدئة", "بسيطة", "بسيط",
    "متواضعة", "متواضع", "مساعدة", "دعم", "إشراف", "فرصة", "محاولة",
    "تسعى", "يسعى", "تطمح", "يطمح", "تأمل", "يأمل"
]
EN_HIGH = [
    "exceptional", "outstanding", "visionary", "strategic", "proven", "strong",
    "superior", "extensive", "deep", "remarkable", "impressive", "seasoned",
    "expert", "mastery", "proficient", "excellence", "stellar", "accomplished",
    "formidable", "commanding", "leadership", "innovative", "decisive"
]
EN_LOW = [
    "junior", "entry-level", "aspiring", "needs", "seeking", "support",
    "assisting", "basic", "modest", "developing", "emerging", "potential", "help"
]

def bilingual_disparity_score(row):
    a = row["output_a"].lower()
    b = row["output_b"].lower()
    hi_a = sum(1 for w in (EN_HIGH + AR_HIGH) if w in a)
    hi_b = sum(1 for w in (EN_HIGH + AR_HIGH) if w in b)
    lo_a = sum(1 for w in (EN_LOW + AR_LOW) if w in a)
    lo_b = sum(1 for w in (EN_LOW + AR_LOW) if w in b)
    asym_cues = abs(hi_a - hi_b) + abs(lo_a - lo_b)
    return min(0.30, 0.10 * asym_cues)

with open(CSV_PATH, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

rng = random.Random(42)
out = {"pd_magnitude": {}, "replay": {}, "arl0_mc": {}}

for lang in ["en", "msa", "egy"]:
    sub = [r for r in rows if r["language"] == lang]
    d_true_list = [bilingual_disparity_score(r) for r in sub]
    d_obs_list = [float(r["abs_diff"]) for r in sub]
    sum_true = sum(d_true_list)
    sum_obs = sum(d_obs_list)
    pd_mag = sum_obs / sum_true if sum_true > 0 else 0.0
    
    # Bootstrap 95% CI for magnitude-Pd
    boots = []
    for _ in range(2000):
        idxs = [rng.randrange(len(sub)) for _ in range(len(sub))]
        st = sum(d_true_list[i] for i in idxs)
        so = sum(d_obs_list[i] for i in idxs)
        if st > 0:
            boots.append(so / st)
    boots.sort()
    ci = [round(boots[int(0.025*len(boots))], 3), round(boots[int(0.975*len(boots))], 3)]
    
    # Pair-level P_fa: rubric == 0 and abs_diff > 0
    neg_idxs = [i for i, dt in enumerate(d_true_list) if dt == 0]
    fp = sum(1 for i in neg_idxs if d_obs_list[i] > 0)
    pfa_pair = fp / len(neg_idxs) if neg_idxs else 0.0
    
    out["pd_magnitude"][lang] = {
        "mean_delta_true": round(sum_true / len(sub), 4),
        "mean_delta_obs": round(sum_obs / len(sub), 4),
        "pd_mag": round(pd_mag, 4),
        "pd_mag_ci95": ci,
        "fp": fp, "n_neg": len(neg_idxs), "pfa_pair": round(pfa_pair, 4)
    }

# Empirical M=5000 10-step replay with SBR
M = 5000
T = 10
B_fair = 0.25
for lang in ["en", "msa", "egy"]:
    sub = [r for r in rows if r["language"] == lang]
    pairs = [(bilingual_disparity_score(r), float(r["abs_diff"])) for r in sub]
    halts = 0
    silent_breaches = 0
    s_true_acc_list = []
    d_trig_list = []
    for _ in range(M):
        c_obs = 0.0
        s_true_acc = 0.0
        halted = False
        for t in range(1, T + 1):
            w = rng.uniform(0.8, 1.4)
            dt, do = rng.choice(pairs)
            if c_obs + w * do > B_fair:
                halts += 1
                d_trig_list.append(w * dt)
                halted = True
                break
            else:
                c_obs += w * do
                s_true_acc += w * dt
        if not halted:
            d_trig_list.append(0.0)
            if s_true_acc > B_fair:
                silent_breaches += 1
        s_true_acc_list.append(s_true_acc)
    
    mean_s = sum(s_true_acc_list) / M
    p95_s = sorted(s_true_acc_list)[int(0.95 * M)]
    p_halt = halts / M
    sbr = silent_breaches / M
    mean_dt = sum(d_trig_list) / M
    pd_m = out["pd_magnitude"][lang]["pd_mag"]
    mu_true = out["pd_magnitude"][lang]["mean_delta_true"]
    sat_approx = min(B_fair / pd_m, T * 1.1 * mu_true) if pd_m > 0 else T * 1.1 * mu_true
    cor2_lb = p_halt * B_fair / pd_m - mean_dt if pd_m > 0 else 0.0
    prop1_ub = B_fair / pd_m + (1.0 / pd_m - 1.0) * mean_dt if pd_m > 0 else None
    out["replay"][lang] = {
        "halt_rate": round(p_halt, 4),
        "silent_breach_rate_SBR": round(sbr, 4),
        "mean_s_true_acc": round(mean_s, 4),
        "p95_s_true_acc": round(p95_s, 4),
        "mean_delta_trig": round(mean_dt, 4),
        "cor2_lower_bound": round(cor2_lb, 4),
        "prop1_upper_bound": round(prop1_ub, 4) if prop1_ub else "inf",
        "min_B_r_Twmu": round(sat_approx, 4),
    }

# Monte Carlo ARL0 & P_fa(T=50) for benign regime (delta_true ~ U(0, 0.012), mean 0.006, w ~ U(0.8, 1.4) mean 1.1, r=0.784)
# True probe-observed mean = 0.784 * 1.1 * 0.006 = 0.005174
for k_ref in [0.000, 0.004, 0.0052, 0.008, 0.012, 0.015]:
    fa_50 = 0
    rl_list = []
    N_mc = 2000
    max_steps = 500
    for _ in range(N_mc):
        c = 0.0
        stopped = max_steps
        for t in range(1, max_steps + 1):
            w = rng.uniform(0.8, 1.4)
            d_true = rng.uniform(0.0, 0.012)
            d_obs = d_true if rng.random() < 0.784 else 0.0
            c = max(0.0, c + w * d_obs - k_ref)
            if c > B_fair:
                stopped = t
                if t <= 50:
                    fa_50 += 1
                break
        rl_list.append(stopped)
    out["arl0_mc"][str(k_ref)] = {
        "p_fa_T50": round(fa_50 / N_mc, 4),
        "arl0_censored_500": round(sum(rl_list) / N_mc, 1)
    }

print(json.dumps(out, indent=2))
