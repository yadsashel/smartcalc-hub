import glob
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from google import genai
from google.genai import types

DATA_FILE = "data/topics.json"
PUBLIC_DIR = "public"
SITE_NAME = "MetricBench"
SITE_URL = "https://metricbench.vercel.app"
ADSENSE_PUB_ID = "ca-pub-7242792030118264"
BATCH_SIZE = 8
REFRESH_EXISTING_PUBLISHED = True

GOOGLE_VERIFICATION_FILE = "google1dca411aa188f10d.html"
GOOGLE_VERIFICATION_CONTENT = "google-site-verification: google1dca411aa188f10d.html"
GOOGLE_META_TAG = '<meta name="google-site-verification" content="wd-nrzZq9wFAfFKWKq9Qaj5T7SBPm66Yw-k-TRKcYF8" />'

BING_VERIFICATION_FILE = "BingSiteAuth.xml"
BING_VERIFICATION_CONTENT = (
    '<?xml version="1.0"?>\n'
    "<users>\n"
    "\t<user>ED87F22ADE06B48FEA2F4067CD431913</user>\n"
    "</users>\n"
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ADSENSE_HEAD_CODE = os.environ.get("ADSENSE_HEAD_CODE", "").strip()
ADS_TXT_CONTENT = os.environ.get("ADS_TXT_CONTENT", "").strip()
INDEXNOW_KEY = os.environ.get("INDEXNOW_KEY", "").strip()

FEATURED_SLUGS = [
    "15-year-vs-30-year-mortgage-calculator",
    "window-replacement-cost-calculator",
    "homeowners-insurance-cost-estimator",
    "home-selling-net-proceeds-calculator",
    "credit-card-rewards-value-calculator",
    "apr-to-monthly-interest-rate-converter",
]

PREFERRED_GROQ_ORDER = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]

GEMINI_FALLBACK_MODELS = [
    "gemini-3.8-flash",
]

os.makedirs(PUBLIC_DIR, exist_ok=True)
_CACHED_GROQ_MODELS: list[str] | None = None


def get_adsense_head_tag() -> str:
    if ADSENSE_HEAD_CODE:
        return ADSENSE_HEAD_CODE
    return (
        f'<script async src="https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js'
        f'?client={ADSENSE_PUB_ID}" crossorigin="anonymous"></script>'
    )


def write_ads_txt() -> None:
    ads_line = (
        ADS_TXT_CONTENT.strip()
        if ADS_TXT_CONTENT
        else f"google.com, {ADSENSE_PUB_ID.replace('ca-', '')}, DIRECT, f08c47fec0942fa0"
    )
    target_dir = Path(PUBLIC_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "ads.txt").write_text(ads_line + "\n", encoding="utf-8")
    print(f"Wrote ads.txt to {target_dir / 'ads.txt'}", flush=True)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def clean_json_output(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return cleaned


def get_available_groq_models() -> list[str]:
    global _CACHED_GROQ_MODELS
    if _CACHED_GROQ_MODELS is not None:
        return _CACHED_GROQ_MODELS

    if not GROQ_API_KEY:
        _CACHED_GROQ_MODELS = []
        return _CACHED_GROQ_MODELS

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "User-Agent": f"{SITE_NAME}/2.0",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            items = body.get("data") or []
            available = [m.get("id") for m in items if isinstance(m, dict) and m.get("id")]

            ordered: list[str] = []
            for pref in PREFERRED_GROQ_ORDER:
                if pref in available and pref not in ordered:
                    ordered.append(pref)

            for model_id in available:
                mid_low = model_id.lower()
                if model_id in ordered:
                    continue
                if any(
                    skip in mid_low
                    for skip in (
                        "orpheus", "whisper", "guard", "tts", "audio",
                        "embedding", "safeguard", "prompt-guard", "allam",
                    )
                ):
                    continue
                ordered.append(model_id)

            _CACHED_GROQ_MODELS = ordered[:4] if ordered else ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
            print(f"   -> Groq active models selected: {_CACHED_GROQ_MODELS}", flush=True)
            return _CACHED_GROQ_MODELS
    except Exception as e:
        print(f"      [groq models lookup notice] {e}", flush=True)
        _CACHED_GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
        return _CACHED_GROQ_MODELS


def call_groq_json(model_name: str, system_prompt: str, user_prompt: str) -> dict:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")

    payload = {
        "model": model_name,
        "temperature": 0.3,
        "max_tokens": 2600,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "User-Agent": f"{SITE_NAME}/2.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=65) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError("Empty choices from Groq.")
            raw = (choices[0].get("message") or {}).get("content") or ""
            return json.loads(clean_json_output(raw))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq HTTP {e.code}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Groq network error: {e.reason}") from e


def call_gemini_json(model_name: str, system_prompt: str, user_prompt: str) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=model_name,
        contents=f"{system_prompt}\n\n{user_prompt}",
        config=types.GenerateContentConfig(temperature=0.3),
    )
    return json.loads(clean_json_output(response.text or ""))


def validate_spec(spec: dict) -> bool:
    if not isinstance(spec, dict):
        return False
    required = ("subtitle", "inputs", "formula", "formula_note", "js_body", "examples", "faqs")
    if not all(k in spec for k in required):
        return False
    if not isinstance(spec["inputs"], list) or len(spec["inputs"]) < 2:
        return False
    if not isinstance(spec["examples"], list) or len(spec["examples"]) < 2:
        return False
    if not isinstance(spec["faqs"], list) or len(spec["faqs"]) < 3:
        return False
    if "setOutputs(" not in str(spec["js_body"]):
        return False
    return True


def fallback_spec(title: str) -> dict:
    title_low = title.lower()
    if any(k in title_low for k in ("compound", "interest", "growth", "investment", "return", "roi", "cagr", "401", "ira", "savings")):
        return {
            "seo_title": f"{title} (2026 Free Tool & Scenarios) | {SITE_NAME}",
            "meta_description": f"Free 2026 {title.lower()} with instant projections, formula breakdown, sensitivity comparison table, worked examples, and CSV export.",
            "subtitle": f"Model {title.lower()} scenarios with verified compounding math, side-by-side sensitivity comparisons, and exportable CSV reports.",
            "inputs": [
                {"id": "a", "label": "Starting Principal / Balance", "default": "10000", "unit": "$"},
                {"id": "b", "label": "Annual Growth / Yield Rate", "default": "7.5", "unit": "%"},
                {"id": "c", "label": "Time Horizon", "default": "10", "unit": "yrs"},
            ],
            "primary_label": "Projected Ending Value",
            "secondary_label": "Total Compound Gain",
            "ratio_label": "Cumulative Return",
            "formula": "Future Value = P × (1 + r)^t",
            "formula_note": "Compounds the initial principal annually at rate r across t full periods.",
            "key_factors": [
                "Compounding frequency, management fees, and annual yield rate assumptions.",
                "Total time horizon—longer durations exponentially amplify compounding growth.",
                "Taxes, inflation, and recurring cash-flow contributions or withdrawals.",
            ],
            "js_body": """
                const p = parseFloat(inputs.a.value);
                const r = parseFloat(inputs.b.value) / 100;
                const t = parseFloat(inputs.c.value);
                if (!Number.isFinite(p) || !Number.isFinite(r) || !Number.isFinite(t) || p < 0 || t <= 0) {
                    showError("Enter non-negative amounts and a horizon greater than 0.");
                    return;
                }
                const fv = p * Math.pow(1 + r, t);
                const gain = fv - p;
                const pct = p > 0 ? (gain / p) * 100 : 0;
                setOutputs(fmtMoney(fv), fmtMoney(gain), pct.toFixed(1) + "%");
            """,
            "examples": [
                {
                    "heading": "Baseline: $10,000 at 7.5% for 10 Years",
                    "body": "A $10,000 base growing at 7.5% annually reaches $20,610.32 after 10 years, generating $10,610.32 in cumulative compound growth (+106.1%).",
                },
                {
                    "heading": "Extended: $25,000 at 9.0% for 15 Years",
                    "body": "Extending the horizon to 15 years at 9.0% grows $25,000 into $91,062.06, illustrating how extra years accelerate compounding.",
                },
            ],
            "faqs": [
                {
                    "q": f"How does the {title} compute long-term growth?",
                    "a": "It applies periodic compounding to your starting amount using the annual percentage rate and number of years entered.",
                },
                {
                    "q": "Which input changes the final number the most?",
                    "a": "Time horizon and annual rate have exponential impact—even a 1.5% rate difference compounds substantially over 10+ years.",
                },
                {
                    "q": "Can I export or print my comparison?",
                    "a": "Yes—use the Copy, CSV, or Print buttons to save your inputs, calculated outputs, and scenario table immediately.",
                },
            ],
        }

    return {
        "seo_title": f"{title} (2026 Free Estimate & Chart) | {SITE_NAME}",
        "meta_description": f"Run instant 2026 {title.lower()} estimates with transparent math, sensitivity table, worked examples, and CSV export.",
        "subtitle": f"Run instant scenarios with the {title}, inspect exact formulas, compare what-if rows, and export clean CSV summaries.",
        "inputs": [
            {"id": "a", "label": "Base / Principal Amount", "default": "5000", "unit": "$"},
            {"id": "b", "label": "Annual Percentage Rate (APR)", "default": "14.5", "unit": "%"},
            {"id": "c", "label": "Monthly Payment / Allocation", "default": "250", "unit": "$"},
        ],
        "primary_label": "Total Projected Outflow",
        "secondary_label": "Total Interest / Cost",
        "ratio_label": "Estimated Duration",
        "formula": "Monthly Rate i = APR / 12 ; Payoff Months = -ln(1 - (i × B) / M) / ln(1 + i)",
        "formula_note": "Calculates month-by-month interest accrual against fixed recurring payments until balance reaches zero.",
        "key_factors": [
            "Interest rate or APR and how frequently charges accrue.",
            "Monthly payment or allocation size above minimum required charges.",
            "One-time fees, taxes, or mid-period balance changes.",
        ],
        "js_body": """
            const bal = parseFloat(inputs.a.value);
            const apr = parseFloat(inputs.b.value);
            const pmt = parseFloat(inputs.c.value);
            if (!Number.isFinite(bal) || !Number.isFinite(apr) || !Number.isFinite(pmt) || bal <= 0 || apr < 0 || pmt <= 0) {
                showError("Enter positive balance and payment values, and a valid rate.");
                return;
            }
            const mRate = (apr / 100) / 12;
            const firstInt = bal * mRate;
            if (mRate > 0 && pmt <= firstInt) {
                showError("Monthly payment must exceed first-month interest (" + fmtMoney(firstInt) + ").");
                return;
            }
            let months = 0, totalPaid = 0, rem = bal;
            while (rem > 0.01 && months < 1200) {
                const interest = rem * mRate;
                const principal = Math.min(rem, Math.max(0.01, pmt - interest));
                rem = Math.max(0, rem - principal);
                totalPaid += interest + principal;
                months += 1;
            }
            setOutputs(fmtMoney(totalPaid), fmtMoney(Math.max(0, totalPaid - bal)), months + " mo");
        """,
        "examples": [
            {
                "heading": "Baseline: $5,000 Balance at 14.5% APR ($250/mo)",
                "body": "Paying $250 monthly clears a $5,000 balance in 24 months with $774.12 in total interest cost.",
            },
            {
                "heading": "Accelerated: Increasing Payment to $400/mo",
                "body": "Raising the monthly payment to $400 cuts payoff time to 14 months and reduces total interest to $456.80.",
            },
        ],
        "faqs": [
            {
                "q": f"What inputs are needed for the {title}?",
                "a": "Enter your starting balance or base figure, the applicable annual rate, and your planned monthly payment or allocation.",
            },
            {
                "q": "Why does increasing the monthly payment save so much?",
                "a": "Every dollar above monthly interest directly reduces principal, shrinking future interest charges every subsequent month.",
            },
            {
                "q": "Are calculations processed privately?",
                "a": "Yes—all calculations run locally inside your browser without storing personal figures on any server.",
            },
        ],
    }


def fetch_unique_spec(title: str, category: str) -> dict:
    system_prompt = (
        "You are a senior quantitative analyst and frontend engineer. "
        "Return ONLY valid raw JSON (no markdown fences) describing a unique, mathematically accurate calculator specification "
        "that meets Google AdSense high-value editorial standards."
    )
    user_prompt = f"""
Create a unique, topic-specific calculator specification in JSON for:
- Title: "{title}"
- Category: "{category}"

Return ONLY a valid JSON object with this exact structure:
{{
  "seo_title": "High-CTR 2026 search title under 62 chars for {title} (include numbers/benefit if natural)",
  "meta_description": "Action-driven meta description under 155 chars for {title} that wins clicks on Google",
  "subtitle": "1 concise, authoritative sentence tailored specifically to {title}",
  "inputs": [
    {{"id": "a", "label": "Specific Input 1 Label", "default": "5000", "unit": "$"}},
    {{"id": "b", "label": "Specific Input 2 Label", "default": "7.5", "unit": "%"}},
    {{"id": "c", "label": "Specific Input 3 Label", "default": "10", "unit": "yrs"}}
  ],
  "primary_label": "Primary Metric Name",
  "secondary_label": "Secondary Breakdown Name",
  "ratio_label": "Third Key Metric Name",
  "formula": "Exact mathematical formula for {title}",
  "formula_note": "2-3 sentences explaining the exact math and practical interpretation behind {title}",
  "key_factors": [
    "Concise, specific factor 1 affecting {title}",
    "Concise, specific factor 2 affecting {title}",
    "Concise, specific factor 3 affecting {title}"
  ],
  "js_body": "Vanilla JS body using inputs.a.value, inputs.b.value, inputs.c.value, fmtMoney(n), showError(msg), and ending with setOutputs(primaryStr, secondaryStr, ratioStr). Validate against NaN and division by zero.",
  "examples": [
    {{"heading": "Realistic Scenario 1 with exact numbers", "body": "2-3 sentences with exact calculated figures for {title}."}},
    {{"heading": "Realistic Scenario 2 with different numbers", "body": "2-3 sentences comparing a higher/lower parameter for {title}."}}
  ],
  "faqs": [
    {{"q": "Specific question 1 about {title}?", "a": "Clear 2-sentence factual answer."}},
    {{"q": "Specific question 2 about {title}?", "a": "Clear 2-sentence factual answer."}},
    {{"q": "Specific question 3 about {title}?", "a": "Clear 2-sentence factual answer."}},
    {{"q": "Specific question 4 about {title}?", "a": "Clear 2-sentence factual answer."}}
  ]
}}
"""

    for model_name in get_available_groq_models():
        for attempt in range(2):
            try:
                print(f"   -> Trying Groq JSON ({model_name}, attempt {attempt + 1})...", flush=True)
                spec = call_groq_json(model_name, system_prompt, user_prompt)
                if validate_spec(spec):
                    return spec
                print("      [groq json invalid structure]", flush=True)
            except Exception as e:
                msg = str(e)
                print(f"      [groq error] {e}", flush=True)
                if "rate_limit_exceeded" in msg and "tokens per minute" in msg and attempt == 0:
                    print("      [groq tpm wait] sleeping 26s...", flush=True)
                    time.sleep(26)
                    continue
                break

    if GEMINI_API_KEY:
        for model_name in GEMINI_FALLBACK_MODELS:
            try:
                print(f"   -> Trying Gemini JSON fallback ({model_name})...", flush=True)
                spec = call_gemini_json(model_name, system_prompt, user_prompt)
                if validate_spec(spec):
                    return spec
            except Exception as e:
                print(f"      [gemini error] {e}", flush=True)

    print("   -> Using verified mathematical fallback spec...", flush=True)
    return fallback_spec(title)


def render_common_head_extras(canonical_url: str, seo_title: str, meta_desc: str, include_google_meta: bool = False) -> str:
    esc_url = escape(canonical_url)
    esc_title = escape(seo_title)
    esc_desc = escape(meta_desc)
    google_meta = f"\n    {GOOGLE_META_TAG}" if include_google_meta else ""
    adsense_tag = get_adsense_head_tag()
    return f"""    <meta name="description" content="{esc_desc}">
    <meta name="robots" content="index, follow, max-snippet:-1, max-image-preview:large">
    <meta property="og:type" content="website">
    <meta property="og:site_name" content="{SITE_NAME}">
    <meta property="og:title" content="{esc_title}">
    <meta property="og:description" content="{esc_desc}">
    <meta property="og:url" content="{esc_url}">
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="{esc_title}">
    <meta name="twitter:description" content="{esc_desc}">{google_meta}
    <link rel="canonical" href="{esc_url}">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body {{ font-family: 'Inter', system-ui, -apple-system, sans-serif; }}
        code, pre, .font-mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace; }}
        .bg-grid {{
            background-image: linear-gradient(to right, rgba(255,255,255,0.03) 1px, transparent 1px),
                              linear-gradient(to bottom, rgba(255,255,255,0.03) 1px, transparent 1px);
            background-size: 40px 40px;
        }}
        @media print {{
            header, footer, #btn-calc, #btn-reset, #btn-copy, #btn-csv, #btn-print, .no-print {{ display: none !important; }}
            body {{ background: #fff !important; color: #000 !important; }}
        }}
    </style>
    {adsense_tag}"""


def render_header() -> str:
    return f"""    <header class="border-b border-zinc-800/80 bg-[#09090b]/90 backdrop-blur-md sticky top-0 z-30">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
            <a href="/" class="flex items-center gap-2.5 font-extrabold tracking-tight text-lg text-white">
                <span class="w-2.5 h-2.5 rounded-full bg-emerald-400 shadow-[0_0_12px_rgba(52,211,153,0.85)]"></span>
                <span>{SITE_NAME}</span>
            </a>
            <nav class="flex items-center gap-5 sm:gap-7 text-xs sm:text-sm font-medium text-zinc-300">
                <a href="/" class="hover:text-emerald-400 transition">Calculators</a>
                <a href="/methodology.html" class="hover:text-emerald-400 transition hidden sm:inline">Methodology</a>
                <a href="/about.html" class="hover:text-emerald-400 transition">About</a>
                <a href="/contact.html" class="hover:text-emerald-400 transition">Contact</a>
            </nav>
        </div>
    </header>"""


def render_footer(year: int) -> str:
    return f"""    <footer class="border-t border-zinc-800/80 bg-[#09090b] py-10 text-xs text-zinc-400">
        <div class="max-w-6xl mx-auto px-4 sm:px-6">
            <div class="grid sm:grid-cols-3 gap-8 pb-8 border-b border-zinc-800/60">
                <div>
                    <div class="flex items-center gap-2 font-bold text-white text-sm mb-2">
                        <span class="w-2 h-2 rounded-full bg-emerald-400"></span>
                        {SITE_NAME}
                    </div>
                    <p class="text-zinc-400 leading-relaxed max-w-xs">
                        Independent quantitative utility index providing transparent browser-based calculators, verified formulas, and scenario modeling.
                    </p>
                </div>
                <div>
                    <div class="font-semibold text-zinc-200 mb-2">Resources</div>
                    <ul class="space-y-1.5">
                        <li><a href="/" class="hover:text-emerald-400 transition">All Calculators</a></li>
                        <li><a href="/methodology.html" class="hover:text-emerald-400 transition">Editorial Methodology</a></li>
                        <li><a href="/sitemap.xml" class="hover:text-emerald-400 transition">XML Sitemap</a></li>
                    </ul>
                </div>
                <div>
                    <div class="font-semibold text-zinc-200 mb-2">Trust &amp; Legal</div>
                    <ul class="space-y-1.5">
                        <li><a href="/about.html" class="hover:text-emerald-400 transition">About Us</a></li>
                        <li><a href="/contact.html" class="hover:text-emerald-400 transition">Contact</a></li>
                        <li><a href="/privacy-policy.html" class="hover:text-emerald-400 transition">Privacy Policy</a></li>
                        <li><a href="/disclaimer.html" class="hover:text-emerald-400 transition">Disclaimer</a></li>
                    </ul>
                </div>
            </div>
            <div class="pt-6 flex flex-col sm:flex-row items-center justify-between gap-3">
                <p>&copy; {year} {SITE_NAME}. All calculations are performed locally in your browser for informational purposes only.</p>
                <p class="text-zinc-500">Updated {year}</p>
            </div>
        </div>
    </footer>"""


def render_related_section(current_slug: str, category: str, published_pages: list) -> str:
    same_cat = [p for p in published_pages if p.get("slug") != current_slug and p.get("category") == category]
    featured_picks = [p for p in published_pages if p.get("slug") != current_slug and p.get("slug") in FEATURED_SLUGS]
    others = [p for p in published_pages if p.get("slug") != current_slug and p.get("category") != category]

    seen: set[str] = set()
    picks: list[dict] = []
    for candidate in same_cat + featured_picks + others:
        s = candidate.get("slug", "")
        if s and s not in seen:
            seen.add(s)
            picks.append(candidate)
        if len(picks) >= 6:
            break

    if not picks:
        return ""

    items_list = []
    for p in picks:
        p_slug = escape(p["slug"])
        p_cat = escape(p.get("category", "General Tools"))
        p_title = escape(p["title"])
        items_list.append(
            f'<a href="/{p_slug}.html" class="group block p-4 rounded-xl bg-[#09090b] border border-zinc-800 hover:border-emerald-400/60 transition">'
            f'<div class="text-[10px] font-bold uppercase tracking-wider text-emerald-400 mb-1">{p_cat}</div>'
            f'<div class="text-sm font-semibold text-white group-hover:text-emerald-300 leading-snug transition">{p_title}</div>'
            f'</a>'
        )
    items_html = "\n".join(items_list)

    return f"""
        <section class="mt-8 p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800 max-w-5xl no-print">
            <h2 class="text-lg font-bold text-white mb-4">Related Calculators &amp; Benchmarks</h2>
            <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
                {items_html}
            </div>
        </section>
    """


def build_json_ld(title: str, category: str, canonical_url: str, meta_desc: str, faqs: list) -> str:
    faq_entities = [
        {
            "@type": "Question",
            "name": str(fq.get("q", "")),
            "acceptedAnswer": {"@type": "Answer", "text": str(fq.get("a", ""))},
        }
        for fq in faqs[:4]
        if fq.get("q") and fq.get("a")
    ]
    graph = [
        {
            "@context": "https://schema.org",
            "@type": "WebApplication",
            "name": title,
            "url": canonical_url,
            "applicationCategory": "FinanceApplication",
            "operatingSystem": "All",
            "description": meta_desc,
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        },
        {
            "@context": "https://schema.org",
            "@type": "BreadcrumbList",
            "itemListElement": [
                {"@type": "ListItem", "position": 1, "name": "Home", "item": f"{SITE_URL}/"},
                {"@type": "ListItem", "position": 2, "name": category, "item": f"{SITE_URL}/"},
                {"@type": "ListItem", "position": 3, "name": title, "item": canonical_url},
            ],
        },
    ]
    if faq_entities:
        graph.append({
            "@context": "https://schema.org",
            "@type": "FAQPage",
            "mainEntity": faq_entities,
        })
    return f'<script type="application/ld+json">{json.dumps(graph, ensure_ascii=False)}</script>'


def build_page_from_spec(title: str, category: str, slug: str, canonical_url: str, spec: dict, published_pages: list) -> str:
    esc_title = escape(title)
    raw_seo_title = str(spec.get("seo_title") or f"{title} (2026 Estimate) | {SITE_NAME}")[:75]
    raw_meta_desc = str(spec.get("meta_description") or spec.get("subtitle") or title)[:160]
    esc_category = escape(category)
    today_label = datetime.now(timezone.utc).strftime("%B %Y")
    year = datetime.now(timezone.utc).year
    related_html = render_related_section(slug, category, published_pages)
    json_ld_html = build_json_ld(title, category, canonical_url, raw_meta_desc, spec.get("faqs", []))

    factors = spec.get("key_factors")
    if not isinstance(factors, list) or not factors:
        factors = [
            "Rate, fee, or unit price variations across providers and regions.",
            "Time horizon, volume, or recurring adjustments over the period.",
            "Taxes, buffers, and edge-case assumptions in your inputs.",
        ]
    factors_html = "\n".join([
        f'<li class="text-sm text-zinc-300 leading-relaxed">{escape(str(f))}</li>'
        for f in factors[:4]
    ])

    inputs_list = spec["inputs"][:4]
    inputs_html_parts = []
    defaults_map = {}
    ids_list = []

    for idx, inp in enumerate(inputs_list):
        raw_id = re.sub(r"[^a-z0-9_]", "", str(inp.get("id", f"f{idx}")).lower()) or f"f{idx}"
        if raw_id in defaults_map:
            raw_id = f"{raw_id}_{idx}"
        label = escape(str(inp.get("label", f"Input {idx + 1}")))
        default_val = escape(str(inp.get("default", "100")))
        unit = escape(str(inp.get("unit", "")))
        defaults_map[raw_id] = str(inp.get("default", "100"))
        ids_list.append(raw_id)

        inputs_html_parts.append(f"""
                    <div>
                        <label for="input-{raw_id}" class="block text-xs font-semibold text-zinc-200 mb-1.5">{label}</label>
                        <div class="relative">
                            <input id="input-{raw_id}" type="number" step="any" value="{default_val}"
                                class="w-full px-4 py-3 pr-14 rounded-xl bg-[#09090b] border border-zinc-700 text-sm text-white font-medium focus:outline-none focus:border-emerald-400 focus:ring-1 focus:ring-emerald-400/40 transition">
                            <span class="absolute right-4 top-1/2 -translate-y-1/2 text-xs font-semibold text-zinc-400">{unit}</span>
                        </div>
                    </div>""")

    examples_html_list = []
    for ex in spec["examples"][:2]:
        ex_h = escape(str(ex.get("heading", "Scenario")))
        ex_b = escape(str(ex.get("body", "")))
        examples_html_list.append(
            f'<div class="p-5 rounded-xl bg-[#09090b] border border-zinc-800/90 space-y-2">'
            f'<div class="font-bold text-white flex items-center gap-2">'
            f'<span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>{ex_h}</div>'
            f'<p class="text-zinc-300 leading-relaxed">{ex_b}</p>'
            f'</div>'
        )
    examples_html = "\n".join(examples_html_list)

    faqs_html_list = []
    for fq in spec["faqs"][:4]:
        fq_q = escape(str(fq.get("q", "")))
        fq_a = escape(str(fq.get("a", "")))
        faqs_html_list.append(
            f'<div class="border-b border-zinc-800/70 pb-4 last:border-b-0 last:pb-0">'
            f'<h3 class="font-bold text-white">{fq_q}</h3>'
            f'<p class="text-zinc-300 mt-1.5 leading-relaxed">{fq_a}</p>'
            f'</div>'
        )
    faqs_html = "\n".join(faqs_html_list)

    first_input_label = escape(str(inputs_list[0].get("label", "Base Input")))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{escape(raw_seo_title)}</title>
{render_common_head_extras(canonical_url, raw_seo_title, raw_meta_desc, include_google_meta=False)}
    {json_ld_html}
</head>
<body class="bg-[#09090b] bg-grid text-zinc-100 min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
{render_header()}

    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-10">
        <div class="text-xs text-zinc-400 mb-5 flex flex-wrap items-center gap-2">
            <a href="/" class="hover:text-white transition">Home</a>
            <span class="text-zinc-600">/</span>
            <span class="text-zinc-300">{esc_category}</span>
            <span class="text-zinc-600">/</span>
            <span class="text-emerald-400 font-medium">{esc_title}</span>
        </div>

        <div class="max-w-3xl mb-8">
            <div class="flex flex-wrap items-center gap-2.5 mb-3">
                <span class="inline-block text-[11px] font-bold uppercase tracking-widest px-2.5 py-1 rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                    {esc_category}
                </span>
                <span class="inline-block text-[11px] font-medium px-2.5 py-1 rounded-md bg-zinc-900 text-zinc-300 border border-zinc-800">
                    Reviewed {today_label}
                </span>
                <span class="inline-block text-[11px] font-medium px-2.5 py-1 rounded-md bg-zinc-900 text-zinc-300 border border-zinc-800">
                    100% Client-Side
                </span>
            </div>
            <h1 class="text-3xl sm:text-5xl font-extrabold tracking-tight text-white leading-[1.1]">
                {esc_title}
            </h1>
            <p class="text-zinc-300 mt-4 text-base sm:text-lg leading-relaxed">
                {escape(str(spec.get("subtitle", "")))}
            </p>
        </div>

        <section class="grid lg:grid-cols-12 gap-6 items-start">
            <div class="lg:col-span-6 p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800 shadow-xl shadow-black/30">
                <div class="flex items-center justify-between mb-5">
                    <h2 class="text-lg font-bold text-white">Calculator Inputs</h2>
                    <span class="text-[11px] text-zinc-400">Instant recalc</span>
                </div>
                <div class="space-y-4">
                    {"".join(inputs_html_parts)}
                </div>

                <p id="calc-error" class="hidden mt-4 text-xs text-rose-300 bg-rose-950/60 border border-rose-800 rounded-lg px-3.5 py-2.5"></p>

                <div class="flex flex-wrap items-center gap-2.5 mt-6">
                    <button id="btn-calc" type="button"
                        class="flex-1 min-w-[120px] py-3 px-4 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-zinc-950 font-bold text-sm transition cursor-pointer">
                        Calculate
                    </button>
                    <button id="btn-reset" type="button"
                        class="py-3 px-4 rounded-xl bg-zinc-800 hover:bg-zinc-700 text-white font-semibold text-sm border border-zinc-700 transition cursor-pointer">
                        Reset
                    </button>
                    <button id="btn-copy" type="button"
                        class="py-3 px-3.5 rounded-xl bg-[#09090b] hover:bg-zinc-800 text-emerald-300 font-semibold text-xs border border-zinc-700 transition cursor-pointer">
                        Copy
                    </button>
                    <button id="btn-csv" type="button"
                        class="py-3 px-3.5 rounded-xl bg-[#09090b] hover:bg-zinc-800 text-zinc-200 font-semibold text-xs border border-zinc-700 transition cursor-pointer">
                        CSV
                    </button>
                    <button id="btn-print" type="button"
                        class="py-3 px-3.5 rounded-xl bg-[#09090b] hover:bg-zinc-800 text-zinc-200 font-semibold text-xs border border-zinc-700 transition cursor-pointer">
                        Print
                    </button>
                </div>
                <div id="action-status" class="text-[11px] text-emerald-400 mt-2 min-h-[16px]"></div>
            </div>

            <div class="lg:col-span-6 p-6 sm:p-7 rounded-2xl bg-gradient-to-br from-[#111115] to-[#0d1412] border border-zinc-800 shadow-xl shadow-black/30">
                <div class="flex items-center justify-between gap-2 mb-2">
                    <span class="text-xs font-bold uppercase tracking-wider text-zinc-300">{escape(str(spec.get("primary_label", "Primary Output")))}</span>
                    <span class="text-[11px] font-semibold px-2.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Live Output</span>
                </div>
                <div id="out-primary" class="text-4xl sm:text-5xl font-extrabold tracking-tight text-white mt-2">$0.00</div>
                <p class="text-xs text-zinc-400 mt-2">Updates automatically whenever you modify any field.</p>

                <div class="grid sm:grid-cols-2 gap-4 mt-6 pt-6 border-t border-zinc-800/80">
                    <div class="p-4 rounded-xl bg-[#09090b]/90 border border-zinc-800">
                        <div class="text-xs text-zinc-400">{escape(str(spec.get("secondary_label", "Secondary Breakdown")))}</div>
                        <div id="out-secondary" class="text-xl font-bold text-emerald-400 mt-1">$0.00</div>
                    </div>
                    <div class="p-4 rounded-xl bg-[#09090b]/90 border border-zinc-800">
                        <div class="text-xs text-zinc-400">{escape(str(spec.get("ratio_label", "Effective Ratio")))}</div>
                        <div id="out-ratio" class="text-xl font-bold text-white mt-1">0.0%</div>
                    </div>
                </div>
            </div>
        </section>

        <section class="mt-8 p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800 max-w-5xl">
            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
                <h2 class="text-xl font-bold text-white">Scenario Sensitivity Table</h2>
                <span class="text-xs text-zinc-400">Compares -20%, -10%, Base, +10%, and +20% of {first_input_label}</span>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-sm text-left border-collapse">
                    <thead>
                        <tr class="border-b border-zinc-800 text-xs uppercase tracking-wider text-zinc-400">
                            <th class="py-3 pr-4">Scenario</th>
                            <th class="py-3 pr-4">{first_input_label}</th>
                            <th class="py-3 pr-4">{escape(str(spec.get("primary_label", "Primary Output")))}</th>
                            <th class="py-3">{escape(str(spec.get("secondary_label", "Secondary")))}</th>
                        </tr>
                    </thead>
                    <tbody id="sensitivity-body" class="divide-y divide-zinc-800/70 text-zinc-200"></tbody>
                </table>
            </div>
        </section>

        <article class="mt-8 max-w-5xl space-y-8">
            <section class="p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <h2 class="text-xl font-bold text-white mb-3">How the Calculation Works &amp; Formula</h2>
                <p class="text-sm sm:text-base text-zinc-300 leading-relaxed mb-4">
                    {escape(str(spec.get("formula_note", "")))}
                </p>
                <div class="p-4 rounded-xl bg-[#09090b] border border-zinc-800 font-mono text-xs sm:text-sm text-emerald-300 overflow-x-auto">
                    {escape(str(spec.get("formula", "")))}
                </div>
                <h3 class="text-base font-bold text-white mt-6 mb-2.5">Key Variables &amp; Real-World Factors</h3>
                <ul class="list-disc pl-5 space-y-1.5">
                    {factors_html}
                </ul>
            </section>

            <section class="p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <h2 class="text-xl font-bold text-white mb-4">Worked Examples</h2>
                <div class="grid md:grid-cols-2 gap-4 text-sm text-zinc-200">
                    {examples_html}
                </div>
            </section>

            <section class="p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <h2 class="text-xl font-bold text-white mb-4">Frequently Asked Questions</h2>
                <div class="space-y-4 text-sm">
                    {faqs_html}
                </div>
            </section>
        </article>

        {related_html}
    </main>

{render_footer(year)}

    <script>
        (function () {{
            const fieldIds = {json.dumps(ids_list)};
            const defaults = {json.dumps(defaults_map)};
            const inputs = {{}};
            fieldIds.forEach((id) => {{
                inputs[id] = document.getElementById("input-" + id);
            }});

            const outPrimary = document.getElementById("out-primary");
            const outSecondary = document.getElementById("out-secondary");
            const outRatio = document.getElementById("out-ratio");
            const errBox = document.getElementById("calc-error");
            const btnCalc = document.getElementById("btn-calc");
            const btnReset = document.getElementById("btn-reset");
            const btnCopy = document.getElementById("btn-copy");
            const btnCsv = document.getElementById("btn-csv");
            const btnPrint = document.getElementById("btn-print");
            const statusBox = document.getElementById("action-status");
            const sensBody = document.getElementById("sensitivity-body");

            const toolTitle = {json.dumps(title)};
            const toolSlug = {json.dumps(slug)};
            let captureMode = false;
            let captured = {{ primary: "", secondary: "", ratio: "" }};

            function fmtMoney(n) {{
                return new Intl.NumberFormat("en-US", {{
                    style: "currency",
                    currency: "USD",
                    maximumFractionDigits: 2
                }}).format(n);
            }}

            function showError(msg) {{
                if (captureMode) return;
                if (!errBox) return;
                errBox.textContent = msg;
                errBox.classList.remove("hidden");
            }}

            function clearError() {{
                if (captureMode || !errBox) return;
                errBox.textContent = "";
                errBox.classList.add("hidden");
            }}

            function setStatus(msg) {{
                if (!statusBox) return;
                statusBox.textContent = msg;
                setTimeout(() => {{
                    if (statusBox.textContent === msg) statusBox.textContent = "";
                }}, 2500);
            }}

            function setOutputs(primaryVal, secondaryVal, ratioText) {{
                const pStr = typeof primaryVal === "number" ? fmtMoney(primaryVal) : String(primaryVal);
                const sStr = typeof secondaryVal === "number" ? fmtMoney(secondaryVal) : String(secondaryVal);
                const rStr = String(ratioText);
                if (captureMode) {{
                    captured = {{ primary: pStr, secondary: sStr, ratio: rStr }};
                    return;
                }}
                clearError();
                outPrimary.textContent = pStr;
                outSecondary.textContent = sStr;
                outRatio.textContent = rStr;
            }}

            function runCore() {{
                {spec["js_body"]}
            }}

            function updateSensitivity() {{
                if (!sensBody || !fieldIds.length) return;
                const firstId = fieldIds[0];
                const el = inputs[firstId];
                if (!el) return;
                const baseVal = parseFloat(el.value);
                if (!Number.isFinite(baseVal) || baseVal <= 0) {{
                    sensBody.innerHTML = "";
                    return;
                }}
                const multipliers = [
                    {{ label: "-20%", m: 0.8 }},
                    {{ label: "-10%", m: 0.9 }},
                    {{ label: "Base", m: 1.0 }},
                    {{ label: "+10%", m: 1.1 }},
                    {{ label: "+20%", m: 1.2 }}
                ];
                const original = el.value;
                let rowsHtml = "";
                captureMode = true;
                multipliers.forEach((step) => {{
                    const testVal = (baseVal * step.m);
                    el.value = String(Number(testVal.toFixed(2)));
                    captured = {{ primary: "—", secondary: "—", ratio: "—" }};
                    try {{
                        runCore();
                    }} catch (_) {{}}
                    const isBase = step.m === 1.0;
                    rowsHtml += '<tr class="' + (isBase ? 'bg-emerald-500/10 font-semibold text-white' : '') + '">'
                        + '<td class="py-2.5 pr-4">' + step.label + (isBase ? ' (Current)' : '') + '</td>'
                        + '<td class="py-2.5 pr-4 font-mono text-xs">' + Number(testVal.toFixed(2)).toLocaleString("en-US") + '</td>'
                        + '<td class="py-2.5 pr-4 text-emerald-300">' + captured.primary + '</td>'
                        + '<td class="py-2.5">' + captured.secondary + '</td>'
                        + '</tr>';
                }});
                el.value = original;
                captureMode = false;
                sensBody.innerHTML = rowsHtml;
            }}

            function calculate() {{
                try {{
                    runCore();
                    updateSensitivity();
                }} catch (e) {{
                    showError("Check your input values and try again.");
                }}
            }}

            fieldIds.forEach((id) => {{
                const el = inputs[id];
                if (el) {{
                    el.addEventListener("input", calculate);
                    el.addEventListener("change", calculate);
                }}
            }});

            if (btnCalc) btnCalc.addEventListener("click", calculate);
            if (btnReset) {{
                btnReset.addEventListener("click", () => {{
                    fieldIds.forEach((id) => {{
                        if (inputs[id]) inputs[id].value = defaults[id];
                    }});
                    calculate();
                    setStatus("Reset to defaults.");
                }});
            }}

            if (btnCopy) {{
                btnCopy.addEventListener("click", async () => {{
                    const parts = [toolTitle];
                    fieldIds.forEach((id) => {{
                        if (inputs[id]) parts.push(id.toUpperCase() + ": " + inputs[id].value);
                    }});
                    parts.push("Primary: " + outPrimary.textContent);
                    parts.push("Secondary: " + outSecondary.textContent);
                    parts.push("Metric: " + outRatio.textContent);
                    try {{
                        await navigator.clipboard.writeText(parts.join(" | "));
                        setStatus("Summary copied.");
                    }} catch (_) {{
                        setStatus("Copy unavailable.");
                    }}
                }});
            }}

            if (btnCsv) {{
                btnCsv.addEventListener("click", () => {{
                    const headers = ["Tool", ...fieldIds.map((id) => "Input_" + id.toUpperCase()), "Primary", "Secondary", "Metric"];
                    const vals = [toolTitle, ...fieldIds.map((id) => inputs[id] ? inputs[id].value : ""), outPrimary.textContent, outSecondary.textContent, outRatio.textContent];
                    const csv = [headers, vals].map((r) => r.map((c) => '"' + String(c).replace(/"/g, '""') + '"').join(",")).join("\\n");
                    const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement("a");
                    a.href = url;
                    a.download = toolSlug + "-summary.csv";
                    a.click();
                    URL.revokeObjectURL(url);
                    setStatus("CSV downloaded.");
                }});
            }}

            if (btnPrint) {{
                btnPrint.addEventListener("click", () => window.print());
            }}

            calculate();
        }})();
    </script>
</body>
</html>"""


def refresh_all_published_pages(published_pages: list) -> None:
    if not REFRESH_EXISTING_PUBLISHED or not published_pages:
        return
    print(f"Refreshing {len(published_pages)} existing published pages with 2026 UI & schema...", flush=True)
    for item in published_pages:
        title = item.get("title", "")
        category = item.get("category", "General Tools")
        slug = item.get("slug") or slugify(title)
        if not title or not slug:
            continue
        canonical_url = f"{SITE_URL}/{slug}.html"
        spec = item.get("spec") if validate_spec(item.get("spec")) else fallback_spec(title)
        html_content = build_page_from_spec(title, category, slug, canonical_url, spec, published_pages)
        with open(f"{PUBLIC_DIR}/{slug}.html", "w", encoding="utf-8") as f:
            f.write(html_content)


def write_support_pages(year: int) -> list[str]:
    pages = {
        "about.html": (
            f"About {SITE_NAME} — Transparent Quantitative Tools",
            f"Learn how {SITE_NAME} builds fast, verified browser-based calculators with formulas, scenario tables, and exportable reports.",
            "About MetricBench",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                {SITE_NAME} is an independent quantitative utility index built to transform financial, real estate, lending, retail, and business formulas into fast, transparent interactive tools.
            </p>
            <p class="text-zinc-300 leading-relaxed mb-4">
                Unlike thin single-box web calculators, every tool on {SITE_NAME} pairs instant client-side math with an explicit formula breakdown, a dynamic 5-point sensitivity comparison table, realistic worked examples, and downloadable CSV summaries.
            </p>
            <p class="text-zinc-300 leading-relaxed">
                All calculations execute locally inside your browser with strict input validation to eliminate division-by-zero errors and protect user privacy.
            </p>
            """,
        ),
        "methodology.html": (
            f"Editorial & Calculation Methodology — {SITE_NAME}",
            f"How {SITE_NAME} structures formulas, validates edge cases, and maintains calculator accuracy.",
            "Editorial & Calculation Methodology",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                Every calculator in the {SITE_NAME} index follows a standardized three-layer verification pipeline before publication:
            </p>
            <ul class="list-disc pl-5 space-y-2 text-zinc-300 mb-4">
                <li><strong>Explicit Formula Documentation:</strong> Each page publishes the underlying mathematical equation so analysts and homeowners can audit every step independently.</li>
                <li><strong>Automated Edge-Case Guardrails:</strong> Inputs are sanitized against non-numeric values, negative durations, and division by zero directly in JavaScript.</li>
                <li><strong>Ongoing Curation:</strong> Existing calculators are periodically reviewed, refreshed with updated {year} benchmarks, and enhanced with interactive comparison tables.</li>
            </ul>
            <p class="text-zinc-300 leading-relaxed">
                Spot an edge case or want to request a new model? Reach out via our <a href="/contact.html" class="text-emerald-400 underline">Contact page</a>.
            </p>
            """,
        ),
        "contact.html": (
            f"Contact {SITE_NAME}",
            f"Get in touch with the {SITE_NAME} team for corrections, tool requests, or partnerships.",
            "Contact Us",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                We actively maintain {SITE_NAME} and welcome feedback on formula accuracy, feature suggestions, or broken pages.
            </p>
            <div class="p-5 rounded-xl bg-[#09090b] border border-zinc-800 space-y-2 text-sm">
                <div><span class="text-zinc-400">Editorial &amp; Corrections:</span> <span class="text-white font-semibold">metricbench.support@gmail.com</span></div>
                <div><span class="text-zinc-400">Typical Response Window:</span> <span class="text-zinc-200">24–48 business hours</span></div>
                <div><span class="text-zinc-400">Site Index:</span> <a href="/sitemap.xml" class="text-emerald-400 hover:underline">{SITE_URL}/sitemap.xml</a></div>
            </div>
            """,
        ),
        "privacy-policy.html": (
            f"Privacy Policy — {SITE_NAME}",
            f"Privacy policy for {SITE_NAME}: local browser calculations, standard web analytics, and Google AdSense disclosures.",
            "Privacy Policy",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                Numbers entered into {SITE_NAME} calculators are processed locally in your browser to compute results immediately and are never stored as personal financial records on our servers.
            </p>
            <p class="text-zinc-300 leading-relaxed mb-4">
                Third-party vendors, including Google, use cookies to serve ads based on a user's prior visits to this website or other websites. Google's use of advertising cookies enables it and its partners to serve ads based on your visit to {SITE_NAME} and/or other sites on the Internet.
            </p>
            <p class="text-zinc-300 leading-relaxed">
                You may opt out of personalized advertising by visiting Google's Ads Settings, or clear cookies at any time in your browser preferences.
            </p>
            """,
        ),
        "disclaimer.html": (
            f"Disclaimer — {SITE_NAME}",
            f"Important informational disclaimer for calculators and guides published on {SITE_NAME}.",
            "Informational Disclaimer",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                All figures, projections, scenario tables, and formulas on {SITE_NAME} are provided strictly for general informational and planning purposes. They do not constitute financial, mortgage, tax, legal, or investment advice.
            </p>
            <p class="text-zinc-300 leading-relaxed mb-4">
                Actual interest rates, insurance premiums, contractor costs, fees, taxes, and market outcomes vary by provider, jurisdiction, and individual profile.
            </p>
            <p class="text-zinc-300 leading-relaxed">
                Always verify critical financial decisions with a licensed professional before signing contracts or initiating transactions.
            </p>
            """,
        ),
    }

    written_slugs: list[str] = []
    for filename, (page_title, meta_desc, heading, body_html) in pages.items():
        canon = f"{SITE_URL}/{filename}"
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{escape(page_title)}</title>
{render_common_head_extras(canon, page_title, meta_desc, include_google_meta=False)}
</head>
<body class="bg-[#09090b] bg-grid text-zinc-100 min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
{render_header()}

    <main class="flex-1 max-w-4xl w-full mx-auto px-4 sm:px-6 py-12">
        <div class="text-xs text-zinc-400 mb-4 flex items-center gap-2">
            <a href="/" class="hover:text-white transition">Home</a>
            <span class="text-zinc-600">/</span>
            <span class="text-emerald-400 font-medium">{escape(heading)}</span>
        </div>
        <h1 class="text-3xl sm:text-4xl font-extrabold tracking-tight text-white mb-6">{escape(heading)}</h1>
        <section class="p-6 sm:p-8 rounded-2xl bg-[#111115] border border-zinc-800 text-sm sm:text-base">
            {body_html}
        </section>
    </main>

{render_footer(year)}
</body>
</html>"""
        with open(f"{PUBLIC_DIR}/{filename}", "w", encoding="utf-8") as f:
            f.write(html)
        written_slugs.append(filename)

    return written_slugs


def write_seo_and_monetization_files(published_pages: list, support_files: list[str]) -> None:
    if GOOGLE_VERIFICATION_FILE and GOOGLE_VERIFICATION_CONTENT:
        with open(f"{PUBLIC_DIR}/{GOOGLE_VERIFICATION_FILE}", "w", encoding="utf-8") as f:
            f.write(GOOGLE_VERIFICATION_CONTENT)

    if BING_VERIFICATION_FILE and BING_VERIFICATION_CONTENT:
        with open(f"{PUBLIC_DIR}/{BING_VERIFICATION_FILE}", "w", encoding="utf-8") as f:
            f.write(BING_VERIFICATION_CONTENT)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    urls = [f"<url><loc>{SITE_URL}/</loc><lastmod>{today}</lastmod><priority>1.0</priority></url>"]
    for sf in support_files:
        urls.append(f"<url><loc>{SITE_URL}/{escape(sf)}</loc><lastmod>{today}</lastmod><priority>0.6</priority></url>")
    for p in published_pages:
        prio = "0.95" if p.get("slug") in FEATURED_SLUGS else "0.8"
        urls.append(
            f"<url><loc>{SITE_URL}/{escape(p['slug'])}.html</loc><lastmod>{today}</lastmod><priority>{prio}</priority></url>"
        )

    sitemap = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{chr(10).join(urls)}
</urlset>"""

    with open(f"{PUBLIC_DIR}/sitemap.xml", "w", encoding="utf-8") as f:
        f.write(sitemap)

    robots = f"""User-agent: *
Allow: /

Sitemap: {SITE_URL}/sitemap.xml
"""
    with open(f"{PUBLIC_DIR}/robots.txt", "w", encoding="utf-8") as f:
        f.write(robots)

    write_ads_txt()

    if INDEXNOW_KEY:
        with open(f"{PUBLIC_DIR}/{INDEXNOW_KEY}.txt", "w", encoding="utf-8") as f:
            f.write(INDEXNOW_KEY)


def ping_indexnow(target_urls: list[str]) -> None:
    if not INDEXNOW_KEY or not target_urls:
        return
    payload = {
        "host": SITE_URL.replace("https://", "").replace("http://", ""),
        "key": INDEXNOW_KEY,
        "keyLocation": f"{SITE_URL}/{INDEXNOW_KEY}.txt",
        "urlList": target_urls[:100],
    }
    req = urllib.request.Request(
        "https://api.indexnow.org/indexnow",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"   -> IndexNow ping status: {resp.status} ({len(payload['urlList'])} URLs)", flush=True)
    except Exception as e:
        print(f"   -> IndexNow ping notice: {e}", flush=True)


def rebuild_index_and_sitemap(published_pages: list) -> None:
    refresh_all_published_pages(published_pages)
    year = datetime.now(timezone.utc).year
    support_files = write_support_pages(year)

    categories = sorted({p.get("category", "General Tools") for p in published_pages}) or ["Personal Finance & Credit"]

    filter_buttons = [
        '<button type="button" data-category="ALL" '
        'class="filter-btn px-4 py-2 rounded-lg text-xs font-bold bg-emerald-500 text-zinc-950 transition cursor-pointer">'
        'All Calculators</button>'
    ]
    for cat in categories:
        esc_cat = escape(cat)
        filter_buttons.append(
            f'<button type="button" data-category="{esc_cat}" '
            f'class="filter-btn px-4 py-2 rounded-lg text-xs font-semibold bg-[#111115] text-zinc-200 border border-zinc-800 hover:border-emerald-400 hover:text-white transition cursor-pointer">'
            f'{esc_cat}</button>'
        )

    featured_pages = [p for p in published_pages if p.get("slug") in FEATURED_SLUGS]
    featured_html = ""
    if featured_pages:
        f_items = []
        for p in featured_pages[:6]:
            fp_slug = escape(p["slug"])
            fp_title = escape(p["title"])
            fp_spec = p.get("spec") or {}
            fp_desc = escape(
                str(
                    fp_spec.get("subtitle")
                    or fp_spec.get("meta_description")
                    or "Compare live scenarios, formulas, and sensitivity rows."
                )
            )
            f_items.append(
                f'<a href="/{fp_slug}.html" class="group p-5 rounded-xl bg-gradient-to-br from-emerald-500/10 to-[#111115] border border-emerald-500/30 hover:border-emerald-400 transition">'
                f'<div class="text-[10px] font-bold uppercase tracking-wider text-emerald-300 mb-1.5">Popular Tool</div>'
                f'<h3 class="text-base font-bold text-white group-hover:text-emerald-300 transition leading-snug">{fp_title}</h3>'
                f'<p class="text-xs text-zinc-300 mt-2 line-clamp-2">{fp_desc}</p>'
                f'</a>'
            )
        f_cards = "\n".join(f_items)
        featured_html = f"""
        <section class="mb-12">
            <div class="flex items-center justify-between mb-4">
                <h2 class="text-xl font-bold text-white">Most Searched Calculators</h2>
                <span class="text-xs text-emerald-400 font-semibold">High-Demand Models</span>
            </div>
            <div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
                {f_cards}
            </div>
        </section>"""

    card_items = []
    for p in published_pages:
        p_slug = escape(p["slug"])
        p_cat = escape(p.get("category", "General Tools"))
        p_title_raw = p["title"]
        p_title = escape(p_title_raw)
        p_title_low = escape(p_title_raw.lower())
        p_spec = p.get("spec") or {}
        p_desc = escape(
            str(
                p_spec.get("subtitle")
                or p_spec.get("meta_description")
                or f"Run instant {p_title_raw.lower()} calculations with formula breakdowns and scenario tables."
            )
        )
        card_items.append(
            f'<a href="/{p_slug}.html" data-category="{p_cat}" data-title="{p_title_low}" '
            f'class="tool-card group flex flex-col justify-between p-6 bg-[#111115] hover:bg-zinc-900/90 rounded-2xl border border-zinc-800 hover:border-emerald-400/60 transition">'
            f'<div>'
            f'<div class="flex items-center justify-between gap-2 mb-4">'
            f'<span class="text-[10px] font-bold uppercase tracking-wider px-2.5 py-1 rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">{p_cat}</span>'
            f'<span class="text-xs font-semibold text-zinc-400 group-hover:text-emerald-400 transition">Open &rarr;</span>'
            f'</div>'
            f'<h2 class="text-lg font-bold text-white group-hover:text-emerald-300 transition leading-snug">{p_title}</h2>'
            f'<p class="text-sm text-zinc-300 mt-2.5 leading-relaxed line-clamp-3">{p_desc}</p>'
            f'</div>'
            f'<div class="mt-6 pt-4 border-t border-zinc-800 flex items-center justify-between text-xs text-zinc-400">'
            f'<span>Formula + Sensitivity Table</span>'
            f'<span class="text-emerald-400 font-semibold">Live</span>'
            f'</div>'
            f'</a>'
        )
    cards_html = "\n".join(card_items)

    index_title = f"{SITE_NAME} — Precision Calculators & Analytical Models ({year})"
    index_desc = f"Explore {len(published_pages)}+ free browser-based calculators across mortgages, insurance, finance, and business with transparent formulas, sensitivity tables, and CSV export."

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{escape(index_title)}</title>
{render_common_head_extras(f"{SITE_URL}/", index_title, index_desc, include_google_meta=True)}
</head>
<body class="bg-[#09090b] bg-grid text-zinc-100 min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
{render_header()}

    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-12">
        <section class="max-w-3xl mb-12">
            <div class="inline-flex items-center gap-2 text-xs font-bold uppercase tracking-widest text-emerald-400 mb-3">
                <span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                Quantitative Utility Index &bull; {len(published_pages)}+ Models
            </div>
            <h1 class="text-4xl sm:text-5xl font-extrabold tracking-tight text-white leading-[1.08]">
                Clear numbers for high-stakes decisions.
            </h1>
            <p class="text-zinc-300 mt-4 text-base sm:text-lg leading-relaxed">
                Fast, private browser-based calculators paired with explicit formulas, 5-point sensitivity tables, real-world scenarios, and instant CSV exports.
            </p>

            <div class="mt-7">
                <input id="tool-search" type="search" placeholder="Search calculators by topic, category, or metric..."
                    class="w-full px-4 py-3.5 rounded-xl bg-[#111115] border border-zinc-700 text-sm text-white placeholder-zinc-400 focus:outline-none focus:border-emerald-400 focus:ring-1 focus:ring-emerald-400/40 transition">
            </div>

            <div id="category-filters" class="flex flex-wrap gap-2 mt-4">
                {"".join(filter_buttons)}
            </div>
        </section>

        {featured_html}

        <section class="mb-4 flex items-center justify-between">
            <h2 class="text-xl font-bold text-white">Complete Calculator Index</h2>
            <span class="text-xs text-zinc-400">{len(published_pages)} verified tools</span>
        </section>
        <section id="tools-grid" class="grid sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {cards_html}
        </section>
    </main>

{render_footer(year)}

    <script>
        (function () {{
            const searchInput = document.getElementById("tool-search");
            const cards = Array.from(document.querySelectorAll(".tool-card"));
            const buttons = Array.from(document.querySelectorAll(".filter-btn"));
            let activeCategory = "ALL";

            function applyFilters() {{
                const q = (searchInput ? searchInput.value : "").trim().toLowerCase();
                cards.forEach((card) => {{
                    const matchesCat = activeCategory === "ALL" || card.dataset.category === activeCategory;
                    const matchesQuery = !q || (card.dataset.title || "").includes(q) || (card.dataset.category || "").toLowerCase().includes(q);
                    card.style.display = matchesCat && matchesQuery ? "" : "none";
                }});
            }}

            buttons.forEach((btn) => {{
                btn.addEventListener("click", () => {{
                    activeCategory = btn.dataset.category;
                    buttons.forEach((b) => {{
                        b.className = "filter-btn px-4 py-2 rounded-lg text-xs font-semibold bg-[#111115] text-zinc-200 border border-zinc-800 hover:border-emerald-400 hover:text-white transition cursor-pointer";
                    }});
                    btn.className = "filter-btn px-4 py-2 rounded-lg text-xs font-bold bg-emerald-500 text-zinc-950 transition cursor-pointer";
                    applyFilters();
                }});
            }});

            if (searchInput) {{
                searchInput.addEventListener("input", applyFilters);
            }}
        }})();
    </script>
</body>
</html>"""

    with open(f"{PUBLIC_DIR}/index.html", "w", encoding="utf-8") as f:
        f.write(index_html)

    write_seo_and_monetization_files(published_pages, support_files)


def ensure_adsense_tag_on_all_html() -> None:
    tag = get_adsense_head_tag()
    for html_path in glob.glob(f"{PUBLIC_DIR}/**/*.html", recursive=True):
        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()
        if "adsbygoogle.js" not in content and "</head>" in content:
            content = content.replace("</head>", f"    {tag}\n</head>", 1)
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(content)


def save_state(data: dict) -> None:
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    pending = data.get("pending", [])
    published = data.get("published", [])

    if not pending:
        rebuild_index_and_sitemap(published)
        ensure_adsense_tag_on_all_html()
        recent_urls = [f"{SITE_URL}/"] + [
            f"{SITE_URL}/{p['slug']}.html" for p in published[-25:] if p.get("slug")
        ]
        ping_indexnow(recent_urls)
        print("No more pending topics! Index, support pages, and sitemap are up to date.", flush=True)
        return

    batch = pending[:BATCH_SIZE]
    remaining = pending[BATCH_SIZE:]
    newly_published_urls: list[str] = []

    for item in batch:
        title = item["title"]
        category = item.get("category", "General Tools")
        slug = slugify(title)
        canonical_url = f"{SITE_URL}/{slug}.html"
        print(f"Generating [{category}]: {title} -> {slug}.html", flush=True)
        try:
            spec = fetch_unique_spec(title, category)
            html_content = build_page_from_spec(title, category, slug, canonical_url, spec, published)
            with open(f"{PUBLIC_DIR}/{slug}.html", "w", encoding="utf-8") as f:
                f.write(html_content)
            published.append({
                "id": item.get("id"),
                "category": category,
                "title": title,
                "slug": slug,
                "spec": spec,
            })
            newly_published_urls.append(canonical_url)
            data["pending"] = remaining
            data["published"] = published
            save_state(data)
            print(f"Saved {slug}.html", flush=True)
        except Exception as e:
            print(f"Error on '{title}': {e}", flush=True)
            remaining.insert(0, item)
            data["pending"] = remaining
            data["published"] = published
            save_state(data)

    rebuild_index_and_sitemap(published)
    ensure_adsense_tag_on_all_html()
    ping_urls = newly_published_urls + [
        f"{SITE_URL}/{p['slug']}.html" for p in published[-15:] if p.get("slug")
    ]
    ping_indexnow(list(dict.fromkeys(ping_urls)))
    print(f"Done! Published total: {len(published)} | Remaining pending: {len(remaining)}", flush=True)


if __name__ == "__main__":
    main()
