import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from html import escape
from google import genai
from google.genai import types

DATA_FILE = "data/topics.json"
PUBLIC_DIR = "public"
SITE_NAME = "MetricBench"
SITE_URL = "https://metricbench.vercel.app"
BATCH_SIZE = 8

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

PREFERRED_GROQ_ORDER = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "qwen/qwen3-32b",
    "deepseek-r1-distill-llama-70b",
    "allam-2-7b",
    "gemma2-9b-it",
    "llama-3.1-8b-instant",
]

GEMINI_FALLBACK_MODELS = [
    "gemini-3.8-flash",
]

os.makedirs(PUBLIC_DIR, exist_ok=True)
_CACHED_GROQ_MODELS: list[str] | None = None


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def clean_html_output(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:html)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    doc_idx = cleaned.lower().find("<!doctype html>")
    if doc_idx == -1:
        doc_idx = cleaned.lower().find("<html")
    if doc_idx > 0:
        cleaned = cleaned[doc_idx:].strip()
    return cleaned


def is_valid_calculator_html(html: str) -> tuple[bool, str]:
    if not html:
        return False, "empty output"
    if len(html) < 2200:
        return False, f"html too short ({len(html)} chars)"
    lowered = html.lower()
    if "<!doctype html>" not in lowered or "</html>" not in lowered:
        return False, "missing html document boundaries"
    if "cdn.tailwindcss.com" not in lowered:
        return False, "missing tailwind cdn"
    if "<script" not in lowered or "</script>" not in lowered:
        return False, "missing script block"
    if not ("<input" in lowered or "<select" in lowered) or "<button" not in lowered:
        return False, "missing interactive controls"
    if 'id="ad-top"' not in lowered or 'id="ad-bottom"' not in lowered:
        return False, "missing ad containers"
    return True, "ok"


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
            "User-Agent": f"{SITE_NAME}/1.0",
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
                    for skip in ("orpheus", "whisper", "guard", "tts", "audio", "embedding", "safeguard", "prompt-guard")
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


def call_groq_chat(model_name: str, system_prompt: str, user_prompt: str) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")

    max_toks = 4096 if "allam" in model_name.lower() or "gemma" in model_name.lower() else 6144
    payload = {
        "model": model_name,
        "temperature": 0.25,
        "max_tokens": max_toks,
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
            "User-Agent": f"{SITE_NAME}/1.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=75) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            choices = body.get("choices") or []
            if not choices:
                raise RuntimeError("Empty choices returned from Groq.")
            message = choices[0].get("message") or {}
            return clean_html_output(message.get("content") or "")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq HTTP {e.code}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Groq network error: {e.reason}") from e


def call_gemini_fallback(model_name: str, system_prompt: str, user_prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=model_name,
        contents=f"{system_prompt}\n\n{user_prompt}",
        config=types.GenerateContentConfig(
            temperature=0.25,
        ),
    )
    return clean_html_output(response.text or "")


def render_footer(year: int) -> str:
    return f"""    <footer class="border-t border-zinc-800 py-8 text-xs text-zinc-400">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-4">
            <p>&copy; {year} {SITE_NAME}. All calculations are provided for informational purposes only.</p>
            <div class="flex flex-wrap items-center gap-5">
                <a href="/" class="hover:text-white transition">Home</a>
                <a href="/about.html" class="hover:text-white transition">About</a>
                <a href="/privacy-policy.html" class="hover:text-white transition">Privacy</a>
                <a href="/disclaimer.html" class="hover:text-white transition">Disclaimer</a>
                <a href="/sitemap.xml" class="hover:text-white transition">Sitemap</a>
            </div>
        </div>
    </footer>"""


def write_support_pages(year: int) -> list[str]:
    pages = {
        "about.html": (
            f"About {SITE_NAME}",
            f"Learn how {SITE_NAME} builds fast, transparent calculators with clear formulas, exportable summaries, and worked examples.",
            "About MetricBench",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                {SITE_NAME} is an analytical calculator index built to turn financial, lending, investment, and quantitative formulas into clean, interactive tools.
            </p>
            <p class="text-zinc-300 leading-relaxed mb-4">
                Every calculator pairs instant browser calculations with explicit formulas, realistic scenarios, copyable/exportable summaries, and direct answers.
            </p>
            <p class="text-zinc-300 leading-relaxed">
                All calculations execute locally in your browser with input validation to prevent invalid states, division by zero, or unverified numbers.
            </p>
            """,
        ),
        "privacy-policy.html": (
            f"Privacy Policy — {SITE_NAME}",
            f"Privacy policy for {SITE_NAME}: local browser calculations, standard web analytics, and display advertising.",
            "Privacy Policy",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                Numbers you enter into {SITE_NAME} calculators are processed locally in your browser to compute results immediately and are not stored as personal records by the site.
            </p>
            <p class="text-zinc-300 leading-relaxed mb-4">
                Standard web analytics and display advertising partners may use cookies or similar browser technologies to measure traffic, maintain performance, and serve ads.
            </p>
            <p class="text-zinc-300 leading-relaxed">
                You can manage or clear cookies and browser storage at any time through your browser settings.
            </p>
            """,
        ),
        "disclaimer.html": (
            f"Disclaimer — {SITE_NAME}",
            f"Important informational disclaimer for calculators and guides published on {SITE_NAME}.",
            "Informational Disclaimer",
            f"""
            <p class="text-zinc-300 leading-relaxed mb-4">
                All figures, projections, and formulas on {SITE_NAME} are provided strictly for general informational and planning purposes. They do not constitute financial, tax, legal, or investment advice.
            </p>
            <p class="text-zinc-300 leading-relaxed mb-4">
                Actual rates, fees, taxes, repayment terms, and market outcomes vary by provider, jurisdiction, and individual circumstances.
            </p>
            <p class="text-zinc-300 leading-relaxed">
                Always verify critical numbers with a qualified advisor before making commitments or transactions.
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
    <meta name="description" content="{escape(meta_desc)}">
    <link rel="canonical" href="{escape(canon)}">
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-[#09090b] text-zinc-100 min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
    <header class="border-b border-zinc-800 bg-[#09090b]/95 backdrop-blur sticky top-0 z-20">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
            <a href="/" class="flex items-center gap-2.5 font-bold tracking-tight text-lg text-white">
                <span class="w-2.5 h-2.5 rounded-full bg-emerald-400"></span>
                <span>{SITE_NAME}</span>
            </a>
            <nav class="flex items-center gap-6 text-xs sm:text-sm text-zinc-300">
                <a href="/" class="hover:text-emerald-400 transition">Calculators</a>
                <a href="/sitemap.xml" class="hover:text-emerald-400 transition">Sitemap</a>
            </nav>
        </div>
    </header>

    <main class="flex-1 max-w-4xl w-full mx-auto px-4 sm:px-6 py-12">
        <div class="text-xs text-zinc-400 mb-4 flex items-center gap-2">
            <a href="/" class="hover:text-white transition">Home</a>
            <span class="text-zinc-600">/</span>
            <span class="text-emerald-400 font-medium">{escape(heading)}</span>
        </div>
        <h1 class="text-3xl sm:text-4xl font-bold tracking-tight text-white mb-6">{escape(heading)}</h1>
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


def render_related_section(current_slug: str, category: str, published_pages: list) -> str:
    same_cat = [p for p in published_pages if p.get("slug") != current_slug and p.get("category") == category]
    others = [p for p in published_pages if p.get("slug") != current_slug and p.get("category") != category]
    picks = (same_cat + others)[:3]
    if not picks:
        return ""

    items_html = "\n".join([
        f'<a href="/{escape(p["slug"])}.html" class="block p-4 rounded-xl bg-[#09090b] border border-zinc-800 hover:border-emerald-400/60 transition">'
        f'<div class="text-[11px] font-semibold uppercase tracking-wider text-emerald-400 mb-1">{escape(p.get("category", "General Tools"))}</div>'
        f'<div class="text-sm font-bold text-white leading-snug">{escape(p["title"])}</div>'
        f'</a>'
        for p in picks
    ])

    return f"""
        <section class="mt-8 p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800 max-w-4xl">
            <h2 class="text-lg font-bold text-white mb-4">Related Calculators</h2>
            <div class="grid sm:grid-cols-3 gap-3.5">
                {items_html}
            </div>
        </section>
    """


def build_editorial_calculator_page(title: str, category: str, slug: str, canonical_url: str, published_pages: list) -> str:
    esc_title = escape(title)
    esc_category = escape(category)
    esc_url = escape(canonical_url)
    title_low = title.lower()
    year = datetime.now(timezone.utc).year
    related_html = render_related_section(slug, category, published_pages)

    if any(k in title_low for k in ("compound", "interest", "growth", "investment", "return", "roi", "cagr")):
        default_a, label_a, unit_a = "10000", "Initial Base Amount", "$"
        default_b, label_b, unit_b = "8.5", "Annual Rate / Growth Factor (%)", "%"
        default_c, label_c, unit_c = "5", "Time Horizon (Years / Periods)", "yrs"
        formula_text = "Projected Value = P × (1 + r)^t"
        formula_note = "Evaluates periodic compounding or growth over time using a clean rate factor and period count."
        calc_js = """
            const p = parseFloat(valA.value);
            const r = parseFloat(valB.value) / 100;
            const t = parseFloat(valC.value);
            if (!Number.isFinite(p) || !Number.isFinite(r) || !Number.isFinite(t) || p < 0 || t <= 0) {
                showError("Enter non-negative numbers and a time horizon greater than zero.");
                return;
            }
            const total = p * Math.pow(1 + r, t);
            const gain = total - p;
            const gainPct = p > 0 ? (gain / p) * 100 : 0;
            setOutputs(total, gain, gainPct.toFixed(1) + "%");
        """
    elif any(k in title_low for k in ("payoff", "debt", "credit card", "loan", "mortgage", "payment")):
        default_a, label_a, unit_a = "4500", "Current Balance / Principal", "$"
        default_b, label_b, unit_b = "19.9", "Annual Rate (APR %)", "%"
        default_c, label_c, unit_c = "220", "Monthly Payment / Allocation", "$"
        formula_text = "Monthly Rate i = APR / 12 ; Months = -ln(1 - (i × B) / M) / ln(1 + i)"
        formula_note = "Models periodic interest accrual against scheduled monthly payments to estimate payoff horizon and total cost."
        calc_js = """
            const bal = parseFloat(valA.value);
            const apr = parseFloat(valB.value);
            const pmt = parseFloat(valC.value);
            if (!Number.isFinite(bal) || !Number.isFinite(apr) || !Number.isFinite(pmt) || bal <= 0 || apr < 0 || pmt <= 0) {
                showError("Enter positive balance and payment values, and a valid non-negative rate.");
                return;
            }
            const monthlyRate = (apr / 100) / 12;
            const firstMonthInterest = bal * monthlyRate;
            if (monthlyRate > 0 && pmt <= firstMonthInterest) {
                showError("Monthly payment must exceed first-month interest (" + fmtMoney(firstMonthInterest) + ") to reduce balance.");
                return;
            }
            let months = 0;
            let totalPaid = 0;
            let rem = bal;
            let guard = 0;
            while (rem > 0.01 && guard < 1200) {
                const interestStep = rem * monthlyRate;
                const principalStep = Math.min(rem, Math.max(0.01, pmt - interestStep));
                rem = Math.max(0, rem - principalStep);
                totalPaid += interestStep + principalStep;
                months += 1;
                guard += 1;
            }
            const totalInterest = Math.max(0, totalPaid - bal);
            setOutputs(totalPaid, totalInterest, months + " mo");
        """
    else:
        default_a, label_a, unit_a = "4200", "Gross / Base Amount", "$"
        default_b, label_b, unit_b = "18", "Adjustment / Deduction Rate (%)", "%"
        default_c, label_c, unit_c = "150", "Fixed Overhead / Offset", "$"
        formula_text = "Net Result = Base × (1 - Rate) - Fixed Adjustment"
        formula_note = "Applies proportional adjustments first, then subtracts fixed recurring items so you see exact net figures."
        calc_js = """
            const base = parseFloat(valA.value);
            const rate = parseFloat(valB.value);
            const fixed = parseFloat(valC.value);
            if (!Number.isFinite(base) || !Number.isFinite(rate) || !Number.isFinite(fixed) || base < 0 || rate < 0 || fixed < 0) {
                showError("Enter valid non-negative values across all fields.");
                return;
            }
            const rateAmount = base * (rate / 100);
            const net = Math.max(0, base - rateAmount - fixed);
            const effectivePct = base > 0 ? ((base - net) / base) * 100 : 0;
            setOutputs(net, rateAmount + fixed, effectivePct.toFixed(1) + "%");
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{esc_title} &mdash; {SITE_NAME}</title>
    <meta name="description" content="Calculate {esc_title.lower()} with an interactive tool, clear formula breakdown, worked examples, and practical guidance on {SITE_NAME}.">
    <link rel="canonical" href="{esc_url}">
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-[#09090b] text-zinc-100 min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
    <header class="border-b border-zinc-800 bg-[#09090b]/95 backdrop-blur sticky top-0 z-20">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
            <a href="/" class="flex items-center gap-2.5 font-bold tracking-tight text-lg text-white">
                <span class="w-2.5 h-2.5 rounded-full bg-emerald-400"></span>
                <span>{SITE_NAME}</span>
            </a>
            <nav class="flex items-center gap-6 text-xs sm:text-sm text-zinc-300">
                <a href="/" class="hover:text-emerald-400 transition">All Tools</a>
                <a href="/sitemap.xml" class="hover:text-emerald-400 transition">Sitemap</a>
            </nav>
        </div>
    </header>

    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-10">
        <div class="text-xs text-zinc-400 mb-4 flex flex-wrap items-center gap-2">
            <a href="/" class="hover:text-white transition">Home</a>
            <span class="text-zinc-600">/</span>
            <span class="text-zinc-300">{esc_category}</span>
            <span class="text-zinc-600">/</span>
            <span class="text-emerald-400 font-medium">{esc_title}</span>
        </div>

        <div class="max-w-3xl mb-8">
            <span class="inline-block text-[11px] font-semibold uppercase tracking-widest px-2.5 py-1 rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 mb-3">
                {esc_category}
            </span>
            <h1 class="text-3xl sm:text-5xl font-bold tracking-tight text-white leading-[1.12]">
                {esc_title}
            </h1>
            <p class="text-zinc-300 mt-3.5 text-base leading-relaxed">
                Adjust inputs to model scenarios immediately, export a quick summary, inspect the formula, and review practical benchmarks below.
            </p>
        </div>

        <div id="ad-top" class="my-6 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400">
            <!-- PASTE AD CODE HERE -->
        </div>

        <section class="grid lg:grid-cols-12 gap-6 items-start">
            <div class="lg:col-span-6 p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <h2 class="text-lg font-semibold text-white mb-5">Calculator Inputs</h2>
                <div class="space-y-4">
                    <div>
                        <label for="input-a" class="block text-xs font-semibold text-zinc-200 mb-1.5">{escape(label_a)}</label>
                        <div class="relative">
                            <input id="input-a" type="number" step="any" value="{escape(default_a)}"
                                class="w-full px-4 py-3 pr-14 rounded-xl bg-[#09090b] border border-zinc-700 text-sm text-white font-medium focus:outline-none focus:border-emerald-400 transition">
                            <span class="absolute right-4 top-1/2 -translate-y-1/2 text-xs font-medium text-zinc-400">{escape(unit_a)}</span>
                        </div>
                    </div>

                    <div>
                        <label for="input-b" class="block text-xs font-semibold text-zinc-200 mb-1.5">{escape(label_b)}</label>
                        <div class="relative">
                            <input id="input-b" type="number" step="any" value="{escape(default_b)}"
                                class="w-full px-4 py-3 pr-14 rounded-xl bg-[#09090b] border border-zinc-700 text-sm text-white font-medium focus:outline-none focus:border-emerald-400 transition">
                            <span class="absolute right-4 top-1/2 -translate-y-1/2 text-xs font-medium text-zinc-400">{escape(unit_b)}</span>
                        </div>
                    </div>

                    <div>
                        <label for="input-c" class="block text-xs font-semibold text-zinc-200 mb-1.5">{escape(label_c)}</label>
                        <div class="relative">
                            <input id="input-c" type="number" step="any" value="{escape(default_c)}"
                                class="w-full px-4 py-3 pr-14 rounded-xl bg-[#09090b] border border-zinc-700 text-sm text-white font-medium focus:outline-none focus:border-emerald-400 transition">
                            <span class="absolute right-4 top-1/2 -translate-y-1/2 text-xs font-medium text-zinc-400">{escape(unit_c)}</span>
                        </div>
                    </div>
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
                </div>
                <div id="action-status" class="text-[11px] text-emerald-400 mt-2 min-h-[16px]"></div>
            </div>

            <div class="lg:col-span-6 p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <div class="flex items-center justify-between gap-2 mb-2">
                    <span class="text-xs font-semibold uppercase tracking-wider text-zinc-300">Primary Output</span>
                    <span class="text-[11px] font-semibold px-2.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Live Result</span>
                </div>
                <div id="out-primary" class="text-4xl sm:text-5xl font-bold tracking-tight text-white mt-2">$0.00</div>
                <p class="text-xs text-zinc-400 mt-2">Updates automatically as inputs change.</p>

                <div class="grid sm:grid-cols-2 gap-4 mt-6 pt-6 border-t border-zinc-800">
                    <div class="p-4 rounded-xl bg-[#09090b] border border-zinc-800">
                        <div class="text-xs text-zinc-400">Secondary Breakdown</div>
                        <div id="out-secondary" class="text-xl font-bold text-emerald-400 mt-1">$0.00</div>
                    </div>
                    <div class="p-4 rounded-xl bg-[#09090b] border border-zinc-800">
                        <div class="text-xs text-zinc-400">Effective Ratio / Horizon</div>
                        <div id="out-ratio" class="text-xl font-bold text-white mt-1">0.0%</div>
                    </div>
                </div>
            </div>
        </section>

        <div id="ad-mid" class="my-8 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400">
            <!-- PASTE AD CODE HERE -->
        </div>

        <article class="mt-8 max-w-4xl space-y-8">
            <section class="p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <h2 class="text-xl font-bold text-white mb-3">How the Calculation Works &amp; Formula</h2>
                <p class="text-sm sm:text-base text-zinc-300 leading-relaxed mb-4">
                    {escape(formula_note)}
                </p>
                <div class="p-4 rounded-xl bg-[#09090b] border border-zinc-800 font-mono text-xs sm:text-sm text-emerald-300 overflow-x-auto">
                    {escape(formula_text)}
                </div>
            </section>

            <section class="p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <h2 class="text-xl font-bold text-white mb-4">Worked Examples</h2>
                <div class="grid md:grid-cols-2 gap-4 text-sm text-zinc-200">
                    <div class="p-4 rounded-xl bg-[#09090b] border border-zinc-800 space-y-2">
                        <div class="font-bold text-white">Scenario A: Conservative Baseline</div>
                        <p class="text-zinc-300 leading-relaxed">
                            Starting with moderate baseline figures and steady recurring parameters highlights how gradual rate differences compound over time without sudden cash-flow strain.
                        </p>
                    </div>
                    <div class="p-4 rounded-xl bg-[#09090b] border border-zinc-800 space-y-2">
                        <div class="font-bold text-white">Scenario B: Higher Allocation / Rate Shift</div>
                        <p class="text-zinc-300 leading-relaxed">
                            Increasing the primary input or tightening fixed adjustments demonstrates how sensitive the final figure is to rate changes versus recurring commitments.
                        </p>
                    </div>
                </div>
            </section>

            <section class="p-6 sm:p-7 rounded-2xl bg-[#111115] border border-zinc-800">
                <h2 class="text-xl font-bold text-white mb-4">Frequently Asked Questions</h2>
                <div class="space-y-4 text-sm">
                    <div>
                        <h3 class="font-bold text-white">How accurate are these estimates for real decisions?</h3>
                        <p class="text-zinc-300 mt-1 leading-relaxed">
                            They provide clean mathematical projections based on the numbers you enter, though real-world taxes, fees, or contract terms can vary.
                        </p>
                    </div>
                    <div>
                        <h3 class="font-bold text-white">Why test multiple scenarios before committing?</h3>
                        <p class="text-zinc-300 mt-1 leading-relaxed">
                            Comparing best-case, baseline, and conservative inputs prevents surprises when rates or monthly commitments shift.
                        </p>
                    </div>
                    <div>
                        <h3 class="font-bold text-white">Are my input numbers stored or sent anywhere?</h3>
                        <p class="text-zinc-300 mt-1 leading-relaxed">
                            All calculations run directly in your browser using standard client-side logic.
                        </p>
                    </div>
                </div>
            </section>
        </article>

        {related_html}

        <div id="ad-bottom" class="my-10 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400">
            <!-- PASTE AD CODE HERE -->
        </div>
    </main>

{render_footer(year)}

    <script>
        (function () {{
            const valA = document.getElementById("input-a");
            const valB = document.getElementById("input-b");
            const valC = document.getElementById("input-c");
            const outPrimary = document.getElementById("out-primary");
            const outSecondary = document.getElementById("out-secondary");
            const outRatio = document.getElementById("out-ratio");
            const errBox = document.getElementById("calc-error");
            const btnCalc = document.getElementById("btn-calc");
            const btnReset = document.getElementById("btn-reset");
            const btnCopy = document.getElementById("btn-copy");
            const btnCsv = document.getElementById("btn-csv");
            const statusBox = document.getElementById("action-status");

            const defaults = {{ a: "{escape(default_a)}", b: "{escape(default_b)}", c: "{escape(default_c)}" }};
            const toolTitle = "{esc_title}";
            const toolSlug = "{escape(slug)}";

            function fmtMoney(n) {{
                return new Intl.NumberFormat("en-US", {{
                    style: "currency",
                    currency: "USD",
                    maximumFractionDigits: 2
                }}).format(n);
            }}

            function showError(msg) {{
                if (!errBox) return;
                errBox.textContent = msg;
                errBox.classList.remove("hidden");
            }}

            function clearError() {{
                if (!errBox) return;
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
                clearError();
                outPrimary.textContent = fmtMoney(primaryVal);
                outSecondary.textContent = fmtMoney(secondaryVal);
                outRatio.textContent = ratioText;
            }}

            function getSummaryText() {{
                return [
                    toolTitle,
                    "Input A (" + valA.value + ")",
                    "Input B (" + valB.value + ")",
                    "Input C (" + valC.value + ")",
                    "Primary Output: " + outPrimary.textContent,
                    "Secondary Breakdown: " + outSecondary.textContent,
                    "Effective Ratio / Horizon: " + outRatio.textContent
                ].join(" | ");
            }}

            function calculate() {{
                {calc_js}
            }}

            [valA, valB, valC].forEach((el) => {{
                if (el) {{
                    el.addEventListener("input", calculate);
                    el.addEventListener("change", calculate);
                }}
            }});

            if (btnCalc) btnCalc.addEventListener("click", calculate);
            if (btnReset) {{
                btnReset.addEventListener("click", () => {{
                    valA.value = defaults.a;
                    valB.value = defaults.b;
                    valC.value = defaults.c;
                    calculate();
                    setStatus("Reset to defaults.");
                }});
            }}

            if (btnCopy) {{
                btnCopy.addEventListener("click", async () => {{
                    const text = getSummaryText();
                    try {{
                        await navigator.clipboard.writeText(text);
                        setStatus("Summary copied.");
                    }} catch (_) {{
                        setStatus("Copy unavailable in this browser.");
                    }}
                }});
            }}

            if (btnCsv) {{
                btnCsv.addEventListener("click", () => {{
                    const rows = [
                        ["Tool", "Input A", "Input B", "Input C", "Primary Output", "Secondary Breakdown", "Ratio / Horizon"],
                        [toolTitle, valA.value, valB.value, valC.value, outPrimary.textContent, outSecondary.textContent, outRatio.textContent]
                    ];
                    const csv = rows.map((r) => r.map((cell) => '"' + String(cell).replace(/"/g, '""') + '"').join(",")).join("\\n");
                    const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
                    const url = URL.createObjectURL(blob);
                    const link = document.createElement("a");
                    link.href = url;
                    link.download = toolSlug + "-summary.csv";
                    link.click();
                    URL.revokeObjectURL(url);
                    setStatus("CSV downloaded.");
                }});
            }}

            calculate();
        }})();
    </script>
</body>
</html>"""


def request_html_from_providers(system_prompt: str, user_prompt: str, fallback_context: dict) -> str:
    last_error = None
    gemini_daily_exhausted = False

    groq_models = get_available_groq_models()
    for model_name in groq_models:
        for attempt in range(2):
            try:
                print(f"   -> Trying Groq ({model_name}, attempt {attempt + 1})...", flush=True)
                html = call_groq_chat(model_name, system_prompt, user_prompt)
                print(f"      [groq] received {len(html)} chars", flush=True)
                ok, reason = is_valid_calculator_html(html)
                if ok:
                    return html
                last_error = RuntimeError(f"Groq quality check failed: {reason}")
                print(f"      [groq check failed] {reason}", flush=True)
                continue
            except Exception as e:
                last_error = e
                print(f"      [groq error] {e}", flush=True)
                msg = str(e)
                if "model_not_found" in msg or "does not exist" in msg or "model_terms_required" in msg:
                    break
                if "rate_limit_exceeded" in msg and "tokens per minute" in msg and attempt == 0:
                    print("      [groq tpm wait] sleeping 26s for rate-limit window...", flush=True)
                    time.sleep(26)
                    continue
                is_transient = any(
                    token in msg
                    for token in ("429", "500", "502", "503", "504", "rate_limit", "over capacity", "timeout", "timed out")
                )
                if is_transient and attempt == 0:
                    time.sleep(3)
                    continue
                break

    if not gemini_daily_exhausted and GEMINI_API_KEY:
        for model_name in GEMINI_FALLBACK_MODELS:
            for attempt in range(2):
                try:
                    print(f"   -> Trying Gemini fallback ({model_name}, attempt {attempt + 1})...", flush=True)
                    html = call_gemini_fallback(model_name, system_prompt, user_prompt)
                    ok, reason = is_valid_calculator_html(html)
                    if ok:
                        return html
                    last_error = RuntimeError(f"Gemini quality check failed: {reason}")
                    print(f"      [gemini check failed] {reason}", flush=True)
                    continue
                except Exception as e:
                    last_error = e
                    msg = str(e)
                    print(f"      [gemini error] {e}", flush=True)
                    if "limit: 20" in msg or "Generate content requests per day limit exceeded" in msg:
                        gemini_daily_exhausted = True
                        break
                    is_transient = any(
                        token in msg
                        for token in ("429", "500", "502", "503", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                    )
                    if is_transient and attempt == 0:
                        time.sleep(2.5)
                        continue
                    break

    print(f"   -> Provider fallback engaged ({last_error}); building full editorial page...", flush=True)
    return build_editorial_calculator_page(
        title=fallback_context["title"],
        category=fallback_context["category"],
        slug=fallback_context["slug"],
        canonical_url=fallback_context["canonical_url"],
        published_pages=fallback_context.get("published_pages", []),
    )


def generate_calculator_page(item: dict, published_pages: list) -> str:
    title = item["title"]
    category = item.get("category", "General Tools")
    slug = slugify(title)
    canonical_url = f"{SITE_URL}/{slug}.html"

    system_prompt = (
        f"You are a principal frontend engineer and senior technical editor for {SITE_NAME}. "
        "You produce clean, self-contained, production-grade HTML5 pages with Tailwind CSS and pure Vanilla JavaScript. "
        "Never use white backgrounds (bg-white) or light gray cards inside dark pages; keep high contrast across all inputs, labels, formulas, and text. "
        "Output ONLY valid raw HTML starting with <!DOCTYPE html> and ending with </html>. Never wrap in markdown fences."
    )

    user_prompt = f"""
Build a complete, standalone, responsive HTML5 page in English for:
- Tool Title: "{title}"
- Category: "{category}"
- Canonical URL: "{canonical_url}"

Strict Quality & High-Contrast Visual Requirements:
1. Load Tailwind CSS via CDN: <script src="https://cdn.tailwindcss.com"></script>
2. Enforce a dark high-contrast palette throughout the entire page: body bg-[#09090b] text-zinc-100, cards bg-[#111115] border-zinc-800, inputs bg-[#09090b] border-zinc-700 text-white, primary actions bg-emerald-500 text-zinc-950, and clear readable text-zinc-200/zinc-300 (never use light white boxes or low-contrast gray on gray).
3. Include a clean header bar with brand "{SITE_NAME}" linking to "/" and a breadcrumb showing "{category} / {title}".
4. Include these ad containers:
   - <div id="ad-top" class="my-6 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400"><!-- PASTE AD CODE HERE --></div>
   - <div id="ad-mid" class="my-8 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400"><!-- PASTE AD CODE HERE --></div>
   - <div id="ad-bottom" class="my-8 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400"><!-- PASTE AD CODE HERE --></div>
5. Build a reliable Vanilla JavaScript calculator card with realistic default inputs so results appear immediately on page load, plus "Calculate" and "Reset" buttons, secondary breakdown figures, and strict protection against division by zero, negative/invalid numbers, and NaN.
6. Below the calculator, provide a thorough, authoritative guide in clean prose with formula, two worked examples, and three practical FAQs.
7. Include a footer mentioning "{SITE_NAME}", an informational disclaimer, and links to "/", "/about.html", "/privacy-policy.html", "/disclaimer.html", and "/sitemap.xml".
8. Include proper <title>, <meta name="description">, and <link rel="canonical" href="{canonical_url}">.
9. Return ONLY raw HTML starting with <!DOCTYPE html> and ending with </html>.
"""

    return request_html_from_providers(
        system_prompt,
        user_prompt,
        fallback_context={
            "title": title,
            "category": category,
            "slug": slug,
            "canonical_url": canonical_url,
            "published_pages": published_pages,
        },
    )


def rebuild_index_and_sitemap(published_pages: list) -> None:
    year = datetime.now(timezone.utc).year
    support_files = write_support_pages(year)

    core_suites = [
        ("Personal Finance & Credit", "Take-home pay, compound growth, debt payoff, and interest cost modeling."),
        ("Loans, Mortgages & Real Estate", "Amortization schedules, monthly payments, down payment impact, and refinancing."),
        ("Investing, Trading & Valuation", "Return on investment, CAGR, portfolio yield, and risk-adjusted metrics."),
        ("Business, SaaS & Pricing", "Unit economics, gross margin, break-even thresholds, and revenue run-rate."),
        ("Statistics, Math & Conversion", "Percentage shifts, weighted averages, ratios, and quantitative conversions."),
    ]

    categories = sorted({p.get("category", "General Tools") for p in published_pages})
    if not categories:
        categories = [name for name, _ in core_suites]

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

    if published_pages:
        cards_html = "\n".join([
            f'<a href="/{escape(p["slug"])}.html" data-category="{escape(p.get("category", "General Tools"))}" '
            f'data-title="{escape(p["title"].lower())}" '
            f'class="tool-card group flex flex-col justify-between p-6 bg-[#111115] hover:bg-zinc-900 rounded-2xl border border-zinc-800 hover:border-emerald-400/60 transition">'
            f'<div>'
            f'<div class="flex items-center justify-between gap-2 mb-4">'
            f'<span class="text-[11px] font-semibold uppercase tracking-wider px-2.5 py-1 rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">{escape(p.get("category", "General Tools"))}</span>'
            f'<span class="text-xs font-semibold text-zinc-300 group-hover:text-emerald-400 transition">Open Tool &rarr;</span>'
            f'</div>'
            f'<h2 class="text-lg font-bold text-white group-hover:text-emerald-300 transition leading-snug">{escape(p["title"])}</h2>'
            f'<p class="text-sm text-zinc-300 mt-2.5 leading-relaxed">Interactive calculator with live breakdown, CSV export, formula guide, worked examples, and FAQs.</p>'
            f'</div>'
            f'<div class="mt-6 pt-4 border-t border-zinc-800 flex items-center justify-between text-xs text-zinc-400">'
            f'<span>Formula &amp; Examples</span>'
            f'<span class="text-emerald-400 font-semibold">Ready</span>'
            f'</div>'
            f'</a>'
            for p in published_pages
        ])
    else:
        cards_html = "\n".join([
            f'<div data-category="{escape(cat_name)}" data-title="{escape(cat_name.lower())} {escape(cat_desc.lower())}" '
            f'class="tool-card flex flex-col justify-between p-6 bg-[#111115] rounded-2xl border border-zinc-800">'
            f'<div>'
            f'<div class="flex items-center justify-between gap-2 mb-4">'
            f'<span class="text-[11px] font-semibold uppercase tracking-wider px-2.5 py-1 rounded-md bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Core Suite</span>'
            f'<span class="text-xs text-zinc-300">Reference</span>'
            f'</div>'
            f'<h2 class="text-lg font-bold text-white leading-snug">{escape(cat_name)}</h2>'
            f'<p class="text-sm text-zinc-300 mt-2.5 leading-relaxed">{escape(cat_desc)}</p>'
            f'</div>'
            f'<div class="mt-6 pt-4 border-t border-zinc-800 flex items-center justify-between text-xs text-zinc-400">'
            f'<span>Standardized Methodology</span>'
            f'<span class="text-emerald-400 font-semibold">Active</span>'
            f'</div>'
            f'</div>'
            for cat_name, cat_desc in core_suites
        ])

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{SITE_NAME} &mdash; Precision Calculators &amp; Analytical Tools</title>
    <meta name="description" content="Clean calculators across finance, business, and quantitative topics with formulas, worked examples, and practical guidance.">
    <link rel="canonical" href="{SITE_URL}/">
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-[#09090b] text-zinc-100 min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
    <header class="border-b border-zinc-800 bg-[#09090b]/95 backdrop-blur sticky top-0 z-20">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
            <a href="/" class="flex items-center gap-2.5 font-bold tracking-tight text-lg text-white">
                <span class="w-2.5 h-2.5 rounded-full bg-emerald-400"></span>
                <span>{SITE_NAME}</span>
            </a>
            <nav class="flex items-center gap-6 text-xs sm:text-sm text-zinc-300">
                <a href="#tools-grid" class="hover:text-emerald-400 transition">Calculators</a>
                <a href="/about.html" class="hover:text-emerald-400 transition">About</a>
                <a href="/sitemap.xml" class="hover:text-emerald-400 transition">Sitemap</a>
            </nav>
        </div>
    </header>

    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-12">
        <section class="max-w-3xl mb-10">
            <p class="text-xs font-semibold uppercase tracking-widest text-emerald-400 mb-3">Quantitative Utility Index</p>
            <h1 class="text-3xl sm:text-5xl font-bold tracking-tight text-white leading-[1.12]">
                Clear numbers for high-stakes decisions.
            </h1>
            <p class="text-zinc-300 mt-4 text-base sm:text-lg leading-relaxed">
                Fast browser-based calculators paired with clear formulas, exportable summaries, real-world scenarios, and practical guidance.
            </p>

            <div class="grid grid-cols-3 gap-3 sm:gap-4 mt-7 max-w-xl">
                <div class="p-4 rounded-xl bg-[#111115] border border-zinc-800">
                    <div class="text-sm sm:text-base font-bold text-white">Instant</div>
                    <div class="text-[11px] text-zinc-400 mt-0.5">Live browser math</div>
                </div>
                <div class="p-4 rounded-xl bg-[#111115] border border-zinc-800">
                    <div class="text-sm sm:text-base font-bold text-emerald-400">Transparent</div>
                    <div class="text-[11px] text-zinc-400 mt-0.5">Explicit formulas</div>
                </div>
                <div class="p-4 rounded-xl bg-[#111115] border border-zinc-800">
                    <div class="text-sm sm:text-base font-bold text-white">Actionable</div>
                    <div class="text-[11px] text-zinc-400 mt-0.5">Export &amp; scenarios</div>
                </div>
            </div>

            <div class="mt-7">
                <input id="tool-search" type="search" placeholder="Search calculators by topic, category, or metric..."
                    class="w-full px-4 py-3.5 rounded-xl bg-[#111115] border border-zinc-700 text-sm text-white placeholder-zinc-400 focus:outline-none focus:border-emerald-400 transition">
            </div>

            <div id="category-filters" class="flex flex-wrap gap-2 mt-4">
                {"".join(filter_buttons)}
            </div>
        </section>

        <div id="ad-top" class="my-8 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400">
            <!-- PASTE AD CODE HERE -->
        </div>

        <section id="tools-grid" class="grid sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {cards_html}
        </section>

        <div id="ad-bottom" class="my-10 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-700 bg-[#111115] text-xs text-zinc-400">
            <!-- PASTE AD CODE HERE -->
        </div>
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

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    urls = [f"<url><loc>{SITE_URL}/</loc><lastmod>{today}</lastmod><priority>1.0</priority></url>"]
    for sf in support_files:
        urls.append(f"<url><loc>{SITE_URL}/{escape(sf)}</loc><lastmod>{today}</lastmod><priority>0.5</priority></url>")
    for p in published_pages:
        urls.append(
            f"<url><loc>{SITE_URL}/{escape(p['slug'])}.html</loc><lastmod>{today}</lastmod><priority>0.8</priority></url>"
        )

    sitemap = f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{chr(10).join(urls)}
</urlset>"""

    with open(f"{PUBLIC_DIR}/sitemap.xml", "w", encoding="utf-8") as f:
        f.write(sitemap)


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
        print("No more pending topics! Index and sitemap are up to date.", flush=True)
        return

    batch = pending[:BATCH_SIZE]
    remaining = pending[BATCH_SIZE:]

    for item in batch:
        title = item["title"]
        category = item.get("category", "General Tools")
        slug = slugify(title)
        print(f"Generating [{category}]: {title} -> {slug}.html", flush=True)
        try:
            html_content = generate_calculator_page(item, published)
            with open(f"{PUBLIC_DIR}/{slug}.html", "w", encoding="utf-8") as f:
                f.write(html_content)
            published.append({
                "id": item.get("id"),
                "category": category,
                "title": title,
                "slug": slug,
            })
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
    print(f"Done! Published total: {len(published)} | Remaining pending: {len(remaining)}", flush=True)


if __name__ == "__main__":
    main()
