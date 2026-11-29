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

GROQ_MODELS = [
    "llama-3.3-70b-versatile",
]

GEMINI_FALLBACK_MODELS = [
    "gemini-3.8-flash",
]

os.makedirs(PUBLIC_DIR, exist_ok=True)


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


def is_valid_calculator_html(html: str) -> bool:
    if not html or len(html) < 2500:
        return False
    lowered = html.lower()
    has_doc = "<!doctype html>" in lowered and "</html>" in lowered
    has_tailwind = "cdn.tailwindcss.com" in lowered
    has_script = "<script" in lowered and "</script>" in lowered
    has_controls = ("<input" in lowered or "<select" in lowered) and "<button" in lowered
    has_ads = 'id="ad-top"' in lowered and 'id="ad-bottom"' in lowered
    return has_doc and has_tailwind and has_script and has_controls and has_ads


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

    # 1. Primary provider: Groq
    for model_name in GROQ_MODELS:
        for attempt in range(2):
            try:
                print(f"   -> Trying Groq ({model_name}, attempt {attempt + 1})...", flush=True)
                html = call_groq_chat(model_name, system_prompt, user_prompt)
                if is_valid_calculator_html(html):
                    return html
                last_error = RuntimeError(f"Groq output failed quality validation ({model_name}).")
                break
            except Exception as e:
                last_error = e
                msg = str(e)
                is_transient = any(
                    token in msg
                    for token in ("429", "500", "502", "503", "504", "rate_limit", "over capacity", "timeout", "timed out")
                )
                if is_transient and attempt == 0:
                    time.sleep(3)
                    continue
                break

    # 2. Secondary fallback provider: Gemini
    for model_name in GEMINI_FALLBACK_MODELS:
        for attempt in range(2):
            try:
                print(f"   -> Trying Gemini fallback ({model_name}, attempt {attempt + 1})...", flush=True)
                html = call_gemini_fallback(model_name, system_prompt, user_prompt)
                if is_valid_calculator_html(html):
                    return html
                last_error = RuntimeError(f"Gemini fallback output failed quality validation ({model_name}).")
                break
            except Exception as e:
                last_error = e
                msg = str(e)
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
    categories = sorted({p.get("category", "General Tools") for p in published_pages})

    filter_buttons = [
        '<button type="button" data-category="ALL" '
        'class="filter-btn px-3.5 py-1.5 rounded-full text-xs font-medium bg-emerald-500 text-zinc-950 transition cursor-pointer">'
        'All Tools</button>'
    ]
    for cat in categories:
        esc_cat = escape(cat)
        filter_buttons.append(
            f'<button type="button" data-category="{esc_cat}" '
            f'class="filter-btn px-3.5 py-1.5 rounded-full text-xs font-medium bg-zinc-900 text-zinc-300 border border-zinc-800 hover:border-zinc-700 transition cursor-pointer">'
            f'{esc_cat}</button>'
        )

    cards_html = "\n".join([
        f'<a href="/{escape(p["slug"])}.html" data-category="{escape(p.get("category", "General Tools"))}" '
        f'data-title="{escape(p["title"].lower())}" '
        f'class="tool-card group block p-5 bg-zinc-900/80 hover:bg-zinc-900 rounded-2xl border border-zinc-800/90 hover:border-emerald-500/40 transition">'
        f'<div class="flex items-center justify-between gap-2 mb-3">'
        f'<span class="text-[11px] font-medium uppercase tracking-wider px-2.5 py-1 rounded-md bg-zinc-800/90 text-emerald-400">{escape(p.get("category", "General Tools"))}</span>'
        f'<span class="text-xs text-zinc-500 group-hover:text-emerald-400 transition">Open &rarr;</span>'
        f'</div>'
        f'<h2 class="text-base font-semibold text-zinc-100 group-hover:text-white leading-snug">{escape(p["title"])}</h2>'
        f'<p class="text-xs text-zinc-400 mt-2 leading-relaxed">Interactive calculator, step-by-step formula, examples &amp; FAQs.</p>'
        f'</a>'
        for p in published_pages
    ])

    index_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{SITE_NAME} &mdash; Precision Calculators &amp; Analytical Tools</title>
    <meta name="description" content="Fast, transparent, and accurate online calculators with formulas, practical examples, and clear answers.">
    <link rel="canonical" href="{SITE_URL}/">
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-zinc-950 text-zinc-100 min-h-screen flex flex-col selection:bg-emerald-500/30 selection:text-emerald-200">
    <header class="border-b border-zinc-900 bg-zinc-950/80 backdrop-blur sticky top-0 z-20">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between">
            <a href="/" class="flex items-center gap-2.5 font-semibold tracking-tight text-lg text-white">
                <span class="w-2.5 h-2.5 rounded-full bg-emerald-400"></span>
                <span>{SITE_NAME}</span>
            </a>
            <span class="text-xs text-zinc-400">{len(published_pages)} Published Tools</span>
        </div>
    </header>

    <main class="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-10">
        <section class="max-w-3xl mb-10">
            <p class="text-xs font-medium uppercase tracking-widest text-emerald-400 mb-2">Quantitative Utility Index</p>
            <h1 class="text-3xl sm:text-5xl font-bold tracking-tight text-white leading-tight">
                Clear numbers for high-stakes decisions.
            </h1>
            <p class="text-zinc-400 mt-3 text-base leading-relaxed">
                Instant browser-based calculators paired with clear formulas, real-world examples, and practical guidance.
            </p>

            <div class="mt-6">
                <input id="tool-search" type="search" placeholder="Search calculators (e.g., interest, take-home pay, percentage)..."
                    class="w-full px-4 py-3 rounded-xl bg-zinc-900 border border-zinc-800 text-sm text-white placeholder-zinc-500 focus:outline-none focus:border-emerald-500">
            </div>

            <div id="category-filters" class="flex flex-wrap gap-2 mt-4">
                {"".join(filter_buttons)}
            </div>
        </section>

        <div id="ad-top" class="my-6 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500">
            <!-- PASTE AD CODE HERE -->
        </div>

        <section id="tools-grid" class="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {cards_html if cards_html else '<p class="text-zinc-400 col-span-full">Tools are being generated. Check back shortly.</p>'}
        </section>

        <div id="ad-bottom" class="my-10 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500">
            <!-- PASTE AD CODE HERE -->
        </div>
    </main>

    <footer class="border-t border-zinc-900 py-8 text-xs text-zinc-500">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-4">
            <p>&copy; {datetime.now(timezone.utc).year} {SITE_NAME}. Calculations are provided for informational purposes.</p>
            <div class="flex items-center gap-5">
                <a href="/" class="hover:text-zinc-300">Home</a>
                <a href="/sitemap.xml" class="hover:text-zinc-300">Sitemap</a>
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
                        b.className = "filter-btn px-3.5 py-1.5 rounded-full text-xs font-medium bg-zinc-900 text-zinc-300 border border-zinc-800 hover:border-zinc-700 transition cursor-pointer";
                    }});
                    btn.className = "filter-btn px-3.5 py-1.5 rounded-full text-xs font-medium bg-emerald-500 text-zinc-950 transition cursor-pointer";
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
