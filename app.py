import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from url_features import extract_lexical_features

# -----------------------------------------------------------------------------
# Page Config
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="URL Sentinel — Offline Phishing Detector",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent


# -----------------------------------------------------------------------------
# Cached Model & Metadata Loader
# -----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    meta_path = BASE_DIR / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError("model_metadata.json not found in the project folder.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    lr_path = BASE_DIR / meta.get("primary_model", "model_tfidf_lr.joblib")
    rf_path = BASE_DIR / meta.get("comparison_model", "model_rf_lexical.joblib")

    if not lr_path.exists():
        raise FileNotFoundError(f"Primary model not found: {lr_path.name}")

    tfidf_lr = joblib.load(lr_path)
    rf_lex = joblib.load(rf_path) if rf_path.exists() else None
    return tfidf_lr, rf_lex, meta


# -----------------------------------------------------------------------------
# Prediction & Explanation Helpers
# -----------------------------------------------------------------------------
def assign_risk_band(prob: float, low_max: float, high_min: float) -> str:
    if prob < low_max:
        return "Low Risk"
    elif prob < high_min:
        return "Medium Risk"
    return "High Risk"


def score_single_url(url: str, tfidf_lr, rf_lex, meta: dict):
    clean_url = url.strip()
    lr_idx = meta["tfidf_lr_phish_prob_index"]
    rf_idx = meta["rf_lex_phish_prob_index"]
    feature_names = meta["lexical_features"]
    low_max = meta["risk_bands"]["low_max"]
    high_min = meta["risk_bands"]["high_min"]

    lr_prob = float(tfidf_lr.predict_proba([clean_url])[0][lr_idx])
    lr_band = assign_risk_band(lr_prob, low_max, high_min)

    lex_dict = extract_lexical_features(clean_url)
    rf_prob = None
    rf_band = None
    if rf_lex is not None:
        lex_df = pd.DataFrame([lex_dict])[feature_names]
        rf_prob = float(rf_lex.predict_proba(lex_df)[0][rf_idx])
        rf_band = assign_risk_band(rf_prob, low_max, high_min)

    return {
        "url": clean_url,
        "lr_prob": lr_prob,
        "lr_band": lr_band,
        "rf_prob": rf_prob,
        "rf_band": rf_band,
        "lexical": lex_dict,
    }


def explain_top_ngrams(pipeline, url: str, top_k: int = 5):
    """Return top character n-grams pushing this specific URL toward Phishing or Legitimate."""
    vec = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    x_row = vec.transform([url])
    names = vec.get_feature_names_out()
    coefs = clf.coef_[0]

    # In sklearn binary LogisticRegression, coef_[0] corresponds to classes_[1].
    # When classes_ == [0, 1], negative weights push toward Phishing (0).
    phish_sign = -1.0 if list(clf.classes_) == [0, 1] else 1.0
    nz_idx = x_row.nonzero()[1]
    if len(nz_idx) == 0:
        return [], []

    phish_contribs = x_row.data * coefs[nz_idx] * phish_sign
    phish_order = np.argsort(phish_contribs)[::-1]
    legit_order = np.argsort(phish_contribs)

    top_phish = [
        (str(names[nz_idx[i]]), round(float(phish_contribs[i]), 4))
        for i in phish_order
        if phish_contribs[i] > 0
    ][:top_k]
    top_legit = [
        (str(names[nz_idx[i]]), round(float(-phish_contribs[i]), 4))
        for i in legit_order
        if phish_contribs[i] < 0
    ][:top_k]
    return top_phish, top_legit


def summarize_lexical_signals(lex: dict):
    """Translate the 13 numeric lexical features into plain-English indicators."""
    warnings = []
    safe_notes = []

    if lex["is_ip_hostname"] == 1:
        warnings.append("Uses a raw **IP address** instead of a domain name.")
    if lex["has_at_symbol"] == 1:
        warnings.append("Contains an **`@` symbol** (often used to disguise the real destination host).")
    if lex["has_percent_encoding"] == 1:
        warnings.append(
            f"Uses **percent-encoding** (`{lex['num_percent_tokens']}` encoded token(s)), which can obfuscate characters."
        )
    if lex["is_https"] == 0:
        warnings.append("Does **not** use HTTPS (`http://` or missing scheme).")
    else:
        safe_notes.append("Uses **HTTPS** scheme (note: phishing sites can also use HTTPS).")

    if lex["num_subdomains"] >= 2:
        warnings.append(f"Has **{lex['num_subdomains']} subdomains** (deep subdomain chains are common in spoofed links).")
    if lex["num_hyphens"] >= 3:
        warnings.append(f"Contains **{lex['num_hyphens']} hyphens** (frequent in lookalike brand domains).")
    if lex["url_length"] > 75:
        warnings.append(f"Unusually long URL (**{lex['url_length']} characters**).")
    if lex["num_digits"] >= 6:
        warnings.append(f"Contains **{lex['num_digits']} digits** (often seen in auto-generated phishing URLs).")
    if lex["path_length"] > 0 or lex["query_length"] > 0:
        warnings.append(
            f"Includes a non-empty path/query (path={lex['path_length']}, query={lex['query_length']} chars)."
        )

    if not warnings:
        safe_notes.append("No common lexical obfuscation flags (`@`, IP host, `%` encoding, excessive length) detected.")

    return warnings, safe_notes


def render_risk_banner(band: str, prob: float):
    pct = f"{prob * 100:.2f}%"
    if band == "Low Risk":
        st.success(
            f"### {band} — Phishing Probability: {pct}\n"
            "No strong phishing pattern detected by the primary URL-only model. Always verify sensitive logins manually."
        )
    elif band == "Medium Risk":
        st.warning(
            f"### {band} — Phishing Probability: {pct}\n"
            "Borderline URL pattern. Do not enter passwords or payment details until you verify the domain independently."
        )
    else:
        st.error(
            f"### {band} — Phishing Probability: {pct}\n"
            "Strong phishing indicators detected. Avoid clicking or entering credentials on this link."
        )


# -----------------------------------------------------------------------------
# Load Artifacts
# -----------------------------------------------------------------------------
try:
    tfidf_lr, rf_lex, meta = load_artifacts()
except Exception as e:
    st.error(f"Failed to load URL Sentinel artifacts: {e}")
    st.info(
        "Make sure `app.py` is in the same folder as `model_tfidf_lr.joblib`, "
        "`model_rf_lexical.joblib`, `model_metadata.json`, and `url_features.py`."
    )
    st.stop()

LOW_MAX = meta["risk_bands"]["low_max"]
HIGH_MIN = meta["risk_bands"]["high_min"]


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("URL Sentinel")
    st.caption("100% Offline Phishing URL Risk Analyzer")
    st.markdown("---")

    st.subheader("Active Configuration")
    st.markdown(f"**Primary Model:** `{meta.get('primary_model', 'model_tfidf_lr.joblib')}`")
    st.markdown("**Type:** Char TF-IDF (3–5) + Logistic Regression")
    show_rf = st.checkbox(
        "Show Comparison Model (Random Forest)",
        value=True,
        disabled=(rf_lex is None),
        help="Compare primary TF-IDF + LR score side by side with the 13-feature Random Forest model.",
    )

    st.markdown("---")
    st.subheader("Locked Risk Bands")
    st.markdown(
        f"- **Low Risk:** `< {LOW_MAX:.0%}`\n"
        f"- **Medium Risk:** `{LOW_MAX:.0%} – {HIGH_MIN:.0%}`\n"
        f"- **High Risk:** `>= {HIGH_MIN:.0%}`"
    )

    st.markdown("---")
    st.info(
        "**Offline Safety Guarantee:** URL Sentinel inspects only the text string you paste. "
        "It never opens, pings, or fetches any external webpage."
    )


# -----------------------------------------------------------------------------
# Main Header & Tabs
# -----------------------------------------------------------------------------
st.title("URL Sentinel — Phishing URL Risk Analyzer")
st.write(
    "Analyze suspicious links offline using **character-level TF-IDF + Logistic Regression** "
    "paired with **13 transparent lexical URL indicators**."
)

tab_single, tab_batch, tab_eval = st.tabs([
    "Single URL Scanner",
    "Batch URL Scanner",
    "Model Evaluation & About",
])


# =============================================================================
# TAB 1: SINGLE URL SCANNER
# =============================================================================
with tab_single:
    if "url_input" not in st.session_state:
        st.session_state["url_input"] = ""

    st.markdown("**Quick Demo URLs:**")
    demo_cols = st.columns(4)
    demos = [
        ("Safe Homepage", "https://www.wikipedia.org"),
        ("Obfuscated IP Phish", "http://paypal.com@198.98.58.123/login%20verify?id=42"),
        ("Suspicious .xyz Login", "https://secure-login-account-verify.xyz/signin"),
        ("Deep-Link Bias Demo", "https://github.com/scikit-learn/scikit-learn"),
    ]
    for col, (label, sample_url) in zip(demo_cols, demos):
        if col.button(label, use_container_width=True):
            st.session_state["url_input"] = sample_url

    with st.form("single_scan_form"):
        st.text_input(
            "Enter or paste a URL to analyze (never visited):",
            key="url_input",
            placeholder="e.g., https://www.example.com or http://secure-login-verify.xyz/signin",
        )
        submitted = st.form_submit_button("Analyze URL", type="primary")

    if submitted or st.session_state.get("url_input"):
        target_url = st.session_state["url_input"].strip()
        if not target_url:
            st.warning("Please enter a URL first.")
        else:
            res = score_single_url(target_url, tfidf_lr, rf_lex, meta)
            lex = res["lexical"]

            render_risk_banner(res["lr_band"], res["lr_prob"])
            st.progress(min(max(res["lr_prob"], 0.0), 1.0))

            # Metrics row
            if show_rf and res["rf_prob"] is not None:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Primary (TF-IDF + LR)", f"{res['lr_prob'] * 100:.2f}%", res["lr_band"], delta_color="off")
                c2.metric("Comparison (Lexical RF)", f"{res['rf_prob'] * 100:.2f}%", res["rf_band"], delta_color="off")
                c3.metric("URL Length", f"{lex['url_length']} chars")
                c4.metric("HTTPS Scheme", "Yes" if lex["is_https"] == 1 else "No")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Primary (TF-IDF + LR)", f"{res['lr_prob'] * 100:.2f}%", res["lr_band"], delta_color="off")
                c2.metric("URL Length", f"{lex['url_length']} chars")
                c3.metric("HTTPS Scheme", "Yes" if lex["is_https"] == 1 else "No")

            # Transparent PhiUSIIL deep-link bias note when relevant
            if (lex["path_length"] > 0 or lex["query_length"] > 0) and res["lr_prob"] >= LOW_MAX:
                st.info(
                    "**Transparency Note (Dataset Bias):** Most legitimate URLs in the UCI PhiUSIIL "
                    "training dataset are bare homepages (`https://www.<domain>`). Legitimate deep links "
                    "containing paths or queries may receive higher risk scores—verify the base domain "
                    "and review the lexical indicators below."
                )

            # Two-column explanations: Lexical indicators + Top N-grams
            left_col, right_col = st.columns(2)

            with left_col:
                st.subheader("Lexical Signals (13 Offline Features)")
                warn_list, safe_list = summarize_lexical_signals(lex)
                if warn_list:
                    st.markdown("**Risk / Attention Indicators:**")
                    for w in warn_list:
                        st.markdown(f"- {w}")
                if safe_list:
                    st.markdown("**Reassuring Signals:**")
                    for s in safe_list:
                        st.markdown(f"- {s}")

            with right_col:
                st.subheader("Top TF-IDF Character Patterns")
                top_phish, top_legit = explain_top_ngrams(tfidf_lr, target_url, top_k=5)
                ng_c1, ng_c2 = st.columns(2)
                with ng_c1:
                    st.markdown("**Pushing → Phishing**")
                    if top_phish:
                        st.dataframe(
                            pd.DataFrame(top_phish, columns=["N-gram", "Weight"]),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.caption("None detected.")
                with ng_c2:
                    st.markdown("**Pushing → Legitimate**")
                    if top_legit:
                        st.dataframe(
                            pd.DataFrame(top_legit, columns=["N-gram", "Weight"]),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.caption("None detected.")

            with st.expander("View All 13 Extracted Lexical Features"):
                feat_df = pd.DataFrame(
                    [{"Feature": k, "Value": v} for k, v in lex.items()]
                )
                st.dataframe(feat_df, hide_index=True, use_container_width=True)


# =============================================================================
# TAB 2: BATCH URL SCANNER
# =============================================================================
with tab_batch:
    st.subheader("Scan Multiple URLs Offline")
    st.write("Paste one URL per line or upload a CSV file containing a **`URL`** column.")

    pasted_urls = st.text_area(
        "Paste URLs (one per line):",
        height=130,
        placeholder="https://www.wikipedia.org\nhttp://paypal.com@198.98.58.123/login%20verify\nhttps://secure-login-account-verify.xyz/signin",
    )
    uploaded_csv = st.file_uploader("Or upload a CSV file (must include a 'URL' column):", type=["csv"])

    if st.button("Run Batch Scan", type="primary"):
        batch_urls = []
        if pasted_urls.strip():
            batch_urls.extend([line.strip() for line in pasted_urls.splitlines() if line.strip()])

        if uploaded_csv is not None:
            try:
                up_df = pd.read_csv(uploaded_csv)
                if "URL" not in up_df.columns:
                    st.error("Uploaded CSV must contain a column named `URL`.")
                else:
                    batch_urls.extend(up_df["URL"].dropna().astype(str).str.strip().tolist())
            except Exception as e:
                st.error(f"Could not read CSV file: {e}")

        if not batch_urls:
            st.warning("Please paste at least one URL or upload a CSV file.")
        else:
            lr_idx = meta["tfidf_lr_phish_prob_index"]
            probs = tfidf_lr.predict_proba(batch_urls)[:, lr_idx]
            bands = [assign_risk_band(float(p), LOW_MAX, HIGH_MIN) for p in probs]

            out_df = pd.DataFrame({
                "URL": batch_urls,
                "Phishing_Prob_%": np.round(probs * 100, 2),
                "Risk_Band": bands,
            })

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Total Scanned", len(out_df))
            b2.metric("Low Risk", int((out_df["Risk_Band"] == "Low Risk").sum()))
            b3.metric("Medium Risk", int((out_df["Risk_Band"] == "Medium Risk").sum()))
            b4.metric("High Risk", int((out_df["Risk_Band"] == "High Risk").sum()))

            st.dataframe(out_df, use_container_width=True, hide_index=True)

            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Batch Results (CSV)",
                data=csv_bytes,
                file_name="url_sentinel_batch_results.csv",
                mime="text/csv",
            )


# =============================================================================
# TAB 3: MODEL EVALUATION & ABOUT
# =============================================================================
with tab_eval:
    st.subheader("Locked Test-Set Evaluation (35,806 Unseen URLs)")
    st.write(
        "All models were trained on the **UCI PhiUSIIL Phishing URL Dataset** (`235,370` cleaned rows) "
        "using a **70% / 15% / 15% hostname-grouped split** with zero domain overlap across Train, Validation, and Test."
    )

    test_metrics = meta.get("test_metrics", {})
    if test_metrics:
        rows = []
        name_map = {
            "tfidf_lr": "TF-IDF (3–5) + Logistic Regression (Primary)",
            "rf_lexical": "Lexical (13 Features) + Random Forest (Comparison)",
        }
        for key, vals in test_metrics.items():
            row = {"Model": name_map.get(key, key)}
            row.update(vals)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # Display Module 05 charts if saved in the same folder
    cm_img = BASE_DIR / "module5_test_confusion_matrices.png"
    roc_img = BASE_DIR / "module5_roc_pr_curves.png"
    if cm_img.exists() or roc_img.exists():
        st.subheader("Diagnostic Plots (Module 05)")
        img_c1, img_c2 = st.columns(2)
        if cm_img.exists():
            img_c1.image(str(cm_img), caption="Locked Test Confusion Matrices", use_container_width=True)
        if roc_img.exists():
            img_c2.image(str(roc_img), caption="Locked Test ROC & Precision–Recall Curves", use_container_width=True)

    st.subheader("Key Scope & Limitations (Honest Audit)")
    st.markdown(
        "- **Offline URL-only scope:** Inspects raw URL strings only—no live DNS lookups, SSL certificate checks, or webpage rendering.\n"
        "- **PhiUSIIL homepage bias:** Legitimate examples in PhiUSIIL are predominantly bare `https://www.` homepages. "
        "An ablation test confirmed that stripping protocol/`www.` drops validation accuracy from `99.59%` to `90.11%` "
        "and hostname-only classification achieves `85.95%` (while learning genuine malicious TLDs such as `.cf`, `.ml`, `.ga`, `.top`).\n"
        "- **Decision support, not a guarantee:** Always pair automated URL risk bands with manual domain verification."
    )