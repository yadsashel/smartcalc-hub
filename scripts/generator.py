import json
import os
import re
from datetime import datetime, timezone
from html import escape
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

DATA_FILE = "data/topics.json"
PUBLIC_DIR = "public"
SITE_NAME = "MetricBench"
SITE_URL = "https://metricbench.vercel.app"
MODEL_NAME = "gemini-3.8-flash"

os.makedirs(PUBLIC_DIR, exist_ok=True)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def generate_calculator_page(item: dict) -> str:
    title = item["title"]
    category = item.get("category", "General Tools")
    slug = slugify(title)
    canonical_url = f"{SITE_URL}/{slug}.html"

    prompt = f"""
You are a senior frontend engineer and technical editorial writer building a flagship page for "{SITE_NAME}", a high-authority online calculation & data utility publication.

Create a complete, standalone, responsive HTML5 page in English for the tool:
- Title / Query: "{title}"
- Category: "{category}"
- Canonical URL: "{canonical_url}"

Design & Editorial Standards (editorial precision, calm authority, zero clutter):
1. Load Tailwind CSS via CDN: <script src="https://cdn.tailwindcss.com"></script>
2. Use a refined dark slate/zinc palette (bg-zinc-950 background, bg-zinc-900/90 elevated surfaces, border-zinc-800 hairlines, crisp emerald/sky accent highlights, high-contrast typography).
3. Include a clean top navigation bar with brand name "{SITE_NAME}" linking back to "/index.html" and a breadcrumb showing "{category} / {title}".
4. Include two clean, unobtrusive ad containers with exact IDs:
  - <div id="ad-top" class="my-6 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500"><!-- PASTE AD CODE HERE --></div>
  - <div id="ad-bottom" class="my-8 flex justify-center min-h-[90px] items-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/40 text-xs text-zinc-500"><!-- PASTE AD CODE HERE --></div>
5. Build a rock-solid, interactive calculator widget in pure Vanilla JavaScript with:
  - Clear labels, units, and sensible realistic default inputs so results appear immediately on load as well as on input/button click.
  - A primary "Calculate" button and a secondary "Reset" button.
  - Clear primary output metric + helpful secondary breakdown figures.
  - Defensive checks against division by zero, negative/invalid numbers, or NaN.
6. Below the calculator card, provide an authoritative, well-structured guide in clean prose:
  - How the calculation works & core formula
  - Two realistic worked examples with numbers
  - 3 concise, practical FAQs
7. Include a clean footer with "{SITE_NAME}", a brief disclaimer that estimates are for informational purposes, and links to "/index.html" and "/sitemap.xml".
8. Include proper <title>, <meta name="description">, and <link rel="canonical" href="{canonical_url}">.
9. Return ONLY raw HTML starting with <!DOCTYPE html>. Never use markdown code fences.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.4,
        ),
    )
    html = (response.text or "").strip()
    html = re.sub(r"^```(?:html)?\s*", "", html, flags=re.IGNORECASE)
    html = re.sub(r"\s*```$", "", html)
    return html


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
