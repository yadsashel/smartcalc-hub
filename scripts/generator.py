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

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

PREFERRED_GROQ_ORDER = [
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama3-70b-8192",
    "qwen/qwen3-32b",
    "deepseek-r1-distill-llama-70b",
    "gemma2-9b-it",
    "llama-3.1-8b-instant",
    "llama3-8b-8192",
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
    if len(html) < 1500:
        return False, f"html too short ({len(html)} chars)"
    lowered = html.lower()
    if "<!doctype html>" not in lowered and "<html" not in lowered:
        return False, "missing html document tag"
    if "</html>" not in lowered:
        return False, "missing closing </html> tag"
    if "<script" not in lowered or "</script>" not in lowered:
        return False, "missing script block"
    if not ("<input" in lowered or "<select" in lowered) or "<button" not in lowered:
        return False, "missing calculator inputs or button"
    if 'id="ad-top"' not in lowered or 'id="ad-bottom"' not in lowered:
        return False, "missing ad-top or ad-bottom container"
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
        with urllib.request.urlopen(req, timeout=30) as resp:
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
                if any(skip in mid_low for skip in ("whisper", "guard", "tts", "audio", "embedding", "vision-safeguard")):
                    continue
                ordered.append(model_id)

            _CACHED_GROQ_MODELS = ordered[:4] if ordered else PREFERRED_GROQ_ORDER[:3]
            print(f"   -> Groq active models selected: {_CACHED_GROQ_MODELS}", flush=True)
            return _CACHED_GROQ_MODELS
    except Exception as e:
        print(f"      [groq models lookup warning] {e}", flush=True)
        _CACHED_GROQ_MODELS = PREFERRED_GROQ_ORDER[:3]
        return _CACHED_GROQ_MODELS


def call_groq_chat(model_name: str, system_prompt: str, user_prompt: str) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")

    payload = {
        "model": model_name,
        "temperature": 0.25,
        "max_tokens": 8192,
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
        with urllib.request.urlopen(req, timeout=90) as resp:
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


def request_html_from_providers(system_prompt: str, user_prompt: str) -> str:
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
                if "model_not_found" in msg or "does not exist" in msg:
                    break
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
                        time.sleep(3)
                        continue
                    break

    raise RuntimeError(f"All providers failed. Last error: {last_error}")


def generate_calculator_page(item: dict) -> str:
    title = item["title"]
    category = item.get("category", "General Tools")
    slug = slugify(title)
    canonical_url = f"{SITE_URL}/{slug}.html"

    system_prompt = (
        f"You are a principal frontend engineer and senior technical editor for {SITE_NAME}. "
        "You produce clean, self-contained, production-grade HTML5 pages with Tailwind CSS and pure Vanilla JavaScript. "
        "Output ONLY valid raw HTML starting with <!DOCTYPE html> and ending with </html>. Never wrap in markdown fences."
    )

    user_prompt = f"""
Build a complete, standalone, responsive HTML5 page in English for:
- Tool Title: "{title}"
- Category: "{category}"
- Canonical URL: "{canonical_url}"

Strict Quality & Editorial Requirements:
1. Load Tailwind CSS via CDN: <script src="https://cdn.tailwindcss.com"></script>
2. Use a cohesive dark slate/zinc palette (bg-zinc-950 page background, bg-zinc-900/90 cards, border-zinc-800 borders, emerald-400/500 accents, high-contrast readable typography).
3. Include a clean header bar with brand "{SITE_NAME}" linking to "/" and a breadcrumb showing "{category} / {title}".
4. Include these exact two ad containers with zero clutter:
   - <div id="ad-top" class="my-6 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500"><!-- PASTE AD CODE HERE --></div>
   - <div id="ad-bottom" class="my-8 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500"><!-- PASTE AD CODE HERE --></div>
5. Build a reliable, accurate Vanilla JavaScript calculator card:
   - Clear input fields with units and realistic default values so results display immediately on page load, as well as on input change or clicking "Calculate".
   - Include both a "Calculate" button and a "Reset" button.
   - Display a prominent primary output metric plus clear secondary breakdown metrics.
   - Guard strictly against division by zero, negative/invalid inputs, and NaN (displaying a clear inline validation notice instead of broken numbers).
6. Below the calculator, write a thorough, authoritative technical guide in clean prose:
   - How the calculation works & explicit formula
   - Two concrete worked examples with realistic numbers
   - Three practical FAQs
7. Include a clean footer mentioning "{SITE_NAME}", a note that calculations are for informational purposes, and links to "/" and "/sitemap.xml".
8. Include proper <title>, <meta name="description">, and <link rel="canonical" href="{canonical_url}">.
9. Return ONLY raw HTML starting with <!DOCTYPE html> and ending with </html>.
"""

    return request_html_from_providers(system_prompt, user_prompt)


def rebuild_index_and_sitemap(published_pages: list) -> None:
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
        'class="filter-btn px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-zinc-950 transition cursor-pointer">'
        'All Calculators</button>'
    ]
    for cat in categories:
        esc_cat = escape(cat)
        filter_buttons.append(
            f'<button type="button" data-category="{esc_cat}" '
            f'class="filter-btn px-4 py-2 rounded-lg text-xs font-medium bg-zinc-900/90 text-zinc-300 border border-zinc-800 hover:border-emerald-500/50 hover:text-white transition cursor-pointer">'
            f'{esc_cat}</button>'
        )

    if published_pages:
        cards_html = "\n".join([
            f'<a href="/{escape(p["slug"])}.html" data-category="{escape(p.get("category", "General Tools"))}" '
            f'data-title="{escape(p["title"].lower())}" '
            f'class="tool-card group flex flex-col justify-between p-6 bg-zinc-900/80 hover:bg-zinc-900 rounded-2xl border border-zinc-800/90 hover:border-emerald-500/40 transition">'
            f'<div>'
            f'<div class="flex items-center justify-between gap-2 mb-4">'
            f'<span class="text-[11px] font-semibold uppercase tracking-wider px-2.5 py-1 rounded-md bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">{escape(p.get("category", "General Tools"))}</span>'
            f'<span class="text-xs font-medium text-zinc-400 group-hover:text-emerald-400 transition">Launch Tool &rarr;</span>'
            f'</div>'
            f'<h2 class="text-lg font-semibold text-white group-hover:text-emerald-300 transition leading-snug">{escape(p["title"])}</h2>'
            f'<p class="text-sm text-zinc-400 mt-2.5 leading-relaxed">Instant calculation engine, underlying formula breakdown, practical scenarios, and answers to common questions.</p>'
            f'</div>'
            f'<div class="mt-6 pt-4 border-t border-zinc-800/80 flex items-center justify-between text-xs text-zinc-500">'
            f'<span>Formula &amp; Examples Included</span>'
            f'<span class="text-zinc-300 font-medium">Interactive</span>'
            f'</div>'
            f'</a>'
            for p in published_pages
        ])
    else:
        cards_html = "\n".join([
            f'<div data-category="{escape(cat_name)}" data-title="{escape(cat_name.lower())} {escape(cat_desc.lower())}" '
            f'class="tool-card flex flex-col justify-between p-6 bg-zinc-900/80 rounded-2xl border border-zinc-800/90">'
            f'<div>'
            f'<div class="flex items-center justify-between gap-2 mb-4">'
            f'<span class="text-[11px] font-semibold uppercase tracking-wider px-2.5 py-1 rounded-md bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">Core Suite</span>'
            f'<span class="text-xs text-zinc-400">Verified Models</span>'
            f'</div>'
            f'<h2 class="text-lg font-semibold text-white leading-snug">{escape(cat_name)}</h2>'
            f'<p class="text-sm text-zinc-400 mt-2.5 leading-relaxed">{escape(cat_desc)}</p>'
            f'</div>'
            f'<div class="mt-6 pt-4 border-t border-zinc-800/80 flex items-center justify-between text-xs text-zinc-500">'
            f'<span>Standardized Methodology</span>'
            f'<span class="text-emerald-400 font-medium">Active Index</span>'
            f'</div>'
            f'</div>'
            for cat_name, cat_desc in core_suites
        ])

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{SITE_NAME} &mdash; Financial, Business &amp; Quantitative Calculators</title>
    <meta name="description" content="Precision financial, business, and quantitative calculators with clear formulas, worked examples, and practical guidance.">
    <link rel="canonical" href="{SITE_URL}/">
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-zinc-950 text-zinc-100 min-h-screen flex flex-col antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
    <header class="border-b border-zinc-900 bg-zinc-950/90 backdrop-blur sticky top-0 z-20">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
            <a href="/" class="flex items-center gap-2.5 font-bold tracking-tight text-lg text-white">
                <span class="w-2.5 h-2.5 rounded-full bg-emerald-400"></span>
                <span>{SITE_NAME}</span>
            </a>
            <nav class="flex items-center gap-6 text-xs sm:text-sm text-zinc-400">
                <a href="#tools-grid" class="hover:text-white transition">Calculators</a>
                <a href="/sitemap.xml" class="hover:text-white transition">Sitemap</a>
            </nav>
        </div>
    </header>

    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-12">
        <section class="max-w-3xl mb-10">
            <p class="text-xs font-semibold uppercase tracking-widest text-emerald-400 mb-3">Financial &amp; Quantitative Reference</p>
            <h1 class="text-3xl sm:text-5xl font-bold tracking-tight text-white leading-[1.12]">
                Accurate numbers for decisive financial &amp; business calls.
            </h1>
            <p class="text-zinc-400 mt-4 text-base sm:text-lg leading-relaxed">
                Clean, fast calculators built for everyday clarity—complete with transparent formulas, real-world examples, and edge-case protection.
            </p>

            <div class="grid grid-cols-3 gap-3 sm:gap-4 mt-7 max-w-xl">
                <div class="p-3.5 rounded-xl bg-zinc-900/70 border border-zinc-800/90">
                    <div class="text-sm sm:text-base font-bold text-white">Instant</div>
                    <div class="text-[11px] text-zinc-400 mt-0.5">Client-side math</div>
                </div>
                <div class="p-3.5 rounded-xl bg-zinc-900/70 border border-zinc-800/90">
                    <div class="text-sm sm:text-base font-bold text-emerald-400">Transparent</div>
                    <div class="text-[11px] text-zinc-400 mt-0.5">Explicit formulas</div>
                </div>
                <div class="p-3.5 rounded-xl bg-zinc-900/70 border border-zinc-800/90">
                    <div class="text-sm sm:text-base font-bold text-white">Practical</div>
                    <div class="text-[11px] text-zinc-400 mt-0.5">Worked examples</div>
                </div>
            </div>

            <div class="mt-7">
                <input id="tool-search" type="search" placeholder="Search by calculator, topic, or metric..."
                    class="w-full px-4 py-3.5 rounded-xl bg-zinc-900/90 border border-zinc-800 text-sm text-white placeholder-zinc-500 focus:outline-none focus:border-emerald-500 transition">
            </div>

            <div id="category-filters" class="flex flex-wrap gap-2 mt-4">
                {"".join(filter_buttons)}
            </div>
        </section>

        <div id="ad-top" class="my-8 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500">
            <!-- PASTE AD CODE HERE -->
        </div>

        <section id="tools-grid" class="grid sm:grid-cols-2 lg:grid-cols-3 gap-5">
            {cards_html}
        </section>

        <div id="ad-bottom" class="my-10 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500">
            <!-- PASTE AD CODE HERE -->
        </div>
    </main>

    <footer class="border-t border-zinc-900 py-8 text-xs text-zinc-500">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-4">
            <p>&copy; {datetime.now(timezone.utc).year} {SITE_NAME}. All figures and calculations are for informational purposes only.</p>
            <div class="flex items-center gap-5">
                <a href="/" class="hover:text-zinc-300 transition">Home</a>
                <a href="/sitemap.xml" class="hover:text-zinc-300 transition">Sitemap</a>
            </div>
        </div>
    </footer>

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
                        b.className = "filter-btn px-4 py-2 rounded-lg text-xs font-medium bg-zinc-900/90 text-zinc-300 border border-zinc-800 hover:border-emerald-500/50 hover:text-white transition cursor-pointer";
                    }});
                    btn.className = "filter-btn px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-500 text-zinc-950 transition cursor-pointer";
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


def main() -> None:
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    pending = data.get("pending", [])
    published = data.get("published", [])

    if not pending:
        print("No more pending topics!", flush=True)
        return

    batch = pending[:5]
    remaining = pending[5:]

    for item in batch:
        title = item["title"]
        category = item.get("category", "General Tools")
        slug = slugify(title)
        print(f"Generating [{category}]: {title} -> {slug}.html", flush=True)
        try:
            html_content = generate_calculator_page(item)
            with open(f"{PUBLIC_DIR}/{slug}.html", "w", encoding="utf-8") as f:
                f.write(html_content)
            published.append({
                "id": item.get("id"),
                "category": category,
                "title": title,
                "slug": slug,
            })
            print(f"Saved {slug}.html", flush=True)
        except Exception as e:
            print(f"Error on '{title}': {e}", flush=True)
            remaining.insert(0, item)

    data["pending"] = remaining
    data["published"] = published

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    rebuild_index_and_sitemap(published)
    print(f"Done! Published total: {len(published)} | Remaining pending: {len(remaining)}", flush=True)


if __name__ == "__main__":
    main()
