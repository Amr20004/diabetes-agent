# scripts/fetch_docs.py
"""Save public health pages as text in data/docs/*.txt (header: SOURCE and TITLE lines).

Run:
  python -m scripts.fetch_docs              download every page not saved yet
  python -m scripts.fetch_docs --force      download every page again
  python -m scripts.fetch_docs --from-html  convert pages you saved from your browser

Some sites (e.g. cdc.gov) block scripts with "403 Forbidden". For those pages:
  1. Open the page in your browser.
  2. Save it: Cmd+S (Mac) / Ctrl+S (Windows), format "Web Page, HTML Only" (Chrome: "Webpage, HTML Only").
  3. Name it exactly <name>.html (names below, e.g. cdc_risk_factors.html) inside data/html/.
  4. Run: python -m scripts.fetch_docs --from-html
"""
import argparse
import re
import time

import requests
from bs4 import BeautifulSoup

from src.config import DOCS_DIR, ROOT

HTML_DIR = ROOT / "data" / "html"

PAGES = [
    ("cdc_risk_factors", "CDC - Diabetes Risk Factors",
     "https://www.cdc.gov/diabetes/risk-factors/index.html"),
    ("cdc_testing", "CDC - Diabetes Testing",
     "https://www.cdc.gov/diabetes/diabetes-testing/index.html"),
    ("cdc_a1c_test", "CDC - A1C Test for Diabetes and Prediabetes",
     "https://www.cdc.gov/diabetes/diabetes-testing/prediabetes-a1c-test.html"),
    ("cdc_symptoms", "CDC - Symptoms of Diabetes",
     "https://www.cdc.gov/diabetes/signs-symptoms/index.html"),
    ("cdc_prevent_type2", "CDC - Preventing Type 2 Diabetes",
     "https://www.cdc.gov/diabetes/prevention-type-2/index.html"),
    ("cdc_lifestyle_program", "CDC - Preventing Type 2 Diabetes with the Lifestyle Change Program",
     "https://www.cdc.gov/diabetes-prevention/lifestyle-change-program/index.html"),
    ("who_fact_sheet", "WHO - Diabetes fact sheet",
     "https://www.who.int/news-room/fact-sheets/detail/diabetes"),
    ("niddk_risk_factors", "NIDDK - Risk Factors for Type 2 Diabetes",
     "https://www.niddk.nih.gov/health-information/diabetes/overview/risk-factors-type-2-diabetes"),
    ("niddk_tests_diagnosis", "NIDDK - Diabetes Tests and Diagnosis",
     "https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis"),
    ("niddk_preventing_type2", "NIDDK - Preventing Type 2 Diabetes",
     "https://www.niddk.nih.gov/health-information/diabetes/overview/preventing-type-2-diabetes"),
    ("niddk_type2", "NIDDK - Type 2 Diabetes",
     "https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes/type-2-diabetes"),
]

# Headers of a normal desktop browser; some sites reject the default Python ones.
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
MIN_LINE_LENGTH = 15   # shorter lines are usually buttons or labels


def extract_main_text(html: str) -> str:
    """Keep the page's main content and drop navigation, scripts and footers."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines = []
    for line in main.get_text("\n").splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) >= MIN_LINE_LENGTH:
            lines.append(line)
    return "\n".join(lines)


def save(name, title, url, text):
    if len(text) < 500:
        print(f"WARNING {name}: only {len(text)} characters, check the file")
    path = DOCS_DIR / f"{name}.txt"
    path.write_text(f"SOURCE: {url}\nTITLE: {title}\n{text}\n", encoding="utf-8")
    print(f"saved   {path.name} ({len(text)} characters)")


def download(force: bool):
    failed = []
    for name, title, url in PAGES:
        if (DOCS_DIR / f"{name}.txt").exists() and not force:
            print(f"skip    {name}.txt (already saved; use --force to download again)")
            continue
        try:
            response = requests.get(url, headers=HEADERS, timeout=30)
            response.raise_for_status()
        except Exception as e:
            print(f"FAILED  {name}: {e}")
            failed.append(name)
            continue
        save(name, title, url, extract_main_text(response.text))
        time.sleep(1)   # be polite to the servers
    if failed:
        print(f"\n{len(failed)} page(s) blocked. Save them from your browser as data/html/<name>.html:")
        for name in failed:
            print(f"  {name}.html  <-  {dict((n, u) for n, _, u in PAGES)[name]}")
        print("then run: python -m scripts.fetch_docs --from-html")


def from_html():
    if not HTML_DIR.exists():
        raise SystemExit(f"Create {HTML_DIR} and save the pages there as <name>.html first.")
    found = 0
    for name, title, url in PAGES:
        path = HTML_DIR / f"{name}.html"
        if path.exists():
            save(name, title, url, extract_main_text(path.read_text(encoding="utf-8", errors="ignore")))
            found += 1
    print(f"Converted {found} saved page(s) from {HTML_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download pages that are already saved")
    parser.add_argument("--from-html", action="store_true", help="convert pages saved in data/html/")
    args = parser.parse_args()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    from_html() if args.from_html else download(args.force)


if __name__ == "__main__":
    main()