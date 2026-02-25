"""
Listing Rank Analyser — R = (0.30·S + 0.25·Q + 0.35·P) × F
Run: python app.py → Open: http://localhost:5000
First time: pip install -r requirements.txt && playwright install chromium
"""
import re, math, json, time, logging
from urllib.parse import urlparse, quote_plus
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from bs4 import BeautifulSoup
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

try:
    from playwright.sync_api import sync_playwright
    HAS_PLAYWRIGHT = True
except ImportError:
    HAS_PLAYWRIGHT = False

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("analyzer")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
}
STOPWORDS = set("the a an and or but in on at to for of with by from is it this that are was be has had have will would could should can do does did not no so if as its into over such than too very just about also more been only other new some them these then all each every any few most up out off down may between after before through during without again both own same which who what when where how why per via set use used one two pack product item buy add basket delivery free click collect price save view details see show home shop store online available stock sold sell range".split())

FIELD_THRESHOLDS = {
    "title_words":   {"ideal": 12, "weight": 0.20, "label": "Title Keywords"},
    "body_chars":    {"ideal": 500, "weight": 0.15, "label": "Body Copy"},
    "selling_chars": {"ideal": 400, "weight": 0.15, "label": "Selling Copy"},
    "usps":          {"ideal": 6, "weight": 0.20, "label": "USPs Filled"},
    "images":        {"ideal": 6, "weight": 0.20, "label": "Images"},
    "facets":        {"ideal": 8, "weight": 0.10, "label": "Facets Filled"},
}
MASTER_W = {"S": 0.30, "Q": 0.25, "P": 0.35}
PERF_W = {"conv": 0.30, "reviews": 0.25, "velocity": 0.25, "returns": 0.20}
CAT_CONV, CAT_STARS, BAYES_M = 0.035, 3.8, 100

def tokenize(text):
    if not text: return []
    return [w for w in re.sub(r"[^a-z0-9\s-]", " ", text.lower()).split() if len(w) > 2 and w not in STOPWORDS]

def extract_text(soup, sels):
    for s in sels:
        el = soup.select_one(s)
        if el: return el.get_text(separator=" ", strip=True)
    return ""

def extract_all_text(soup, sels):
    return "\n".join(el.get_text(separator=" ", strip=True) for s in sels for el in soup.select(s) if len(el.get_text(strip=True)) > 10)

def needs_js(url):
    d = urlparse(url).netloc.lower()
    return any(s in d for s in ["diy.com", "screwfix.com", "wickes.co.uk"])

def scrape_with_playwright(url, timeout=25000):
    if not HAS_PLAYWRIGHT:
        raise RuntimeError("Playwright not installed. Run: pip install playwright && playwright install chromium")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--no-sandbox","--disable-setuid-sandbox","--disable-dev-shm-usage"])
        ctx = browser.new_context(user_agent=HEADERS["User-Agent"], viewport={"width":1440,"height":900}, locale="en-GB")
        page = ctx.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=timeout)
            for sel in ["#onetrust-accept-btn-handler","button:has-text('Accept All')","button:has-text('Accept all')"]:
                try:
                    btn = page.query_selector(sel)
                    if btn and btn.is_visible(): btn.click(); page.wait_for_timeout(500); break
                except: pass
            page.wait_for_timeout(4000)
            for sel in ["h1","#productTitle","[data-testid*='title']"]:
                try: page.wait_for_selector(sel, timeout=5000); break
                except: pass
            return BeautifulSoup(page.content(), "html.parser")
        finally:
            browser.close()

def fetch_page(url, timeout=15):
    r = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")

def smart_fetch(url):
    if needs_js(url) and HAS_PLAYWRIGHT:
        try: return scrape_with_playwright(url)
        except Exception as e:
            log.warning(f"Playwright failed ({e}), trying requests...")
            return fetch_page(url)
    try: return fetch_page(url)
    except:
        if HAS_PLAYWRIGHT: return scrape_with_playwright(url)
        raise

def count_images(soup):
    seen = set()
    for img in soup.select("img"):
        src = img.get("src","") or img.get("data-src","") or ""
        if src and len(src) > 30 and not any(x in src.lower() for x in ["icon","logo","placeholder","sprite","grey","pixel","tracking"]):
            seen.add(src.split("?")[0].split("._")[0])
    return max(len(seen), 1)

def scrape_bq(soup, url):
    d = {"platform":"B&Q","url":url}
    d["title"] = extract_text(soup, ["h1[data-testid='product-title']","h1.product-title",".pdp-title h1","h1"])
    pe = soup.select_one("[data-testid='product-price'],.product-price,.price-current")
    d["price"] = pe.get_text(strip=True)[:20] if pe else ""
    d["image_count"] = count_images(soup)
    d["description"] = extract_all_text(soup, ["[data-testid*='description']",".product-description","#product-description","[class*='description'] p"])
    bullets = [li.get_text(strip=True) for s in [".product-features li","[class*='feature'] li","[class*='usp'] li",".key-features li","[data-testid*='feature'] li"] for li in soup.select(s) if 10 < len(li.get_text(strip=True)) < 300]
    d["bullet_points"] = "\n".join(bullets)
    d["usp_count"] = len(bullets)
    d["selling_copy"] = extract_all_text(soup, ["[class*='selling']","[class*='highlight']"]) or d["bullet_points"]
    try:
        re_ = soup.select_one("[class*='rating'] [class*='value'],[data-testid*='rating'],.bv-rating")
        d["rating"] = min(float(re.search(r"[\d.]+", re_.get_text()).group()), 5) if re_ else None
    except: d["rating"] = None
    try:
        rc = soup.select_one("[class*='review-count'],[data-testid*='review'],.bv-count")
        d["review_count"] = int(re.search(r"\d+", rc.get_text().replace(",","")).group()) if rc else 0
    except: d["review_count"] = 0
    d["facet_count"] = min(len(soup.select("table tr,dl dt,[class*='specification'] tr,[class*='spec'] tr")), 20)
    be = soup.select_one("[class*='brand'],[data-testid*='brand']")
    d["brand"] = be.get_text(strip=True) if be else (d["title"].split()[0] if d["title"] else "")
    cr = soup.select("[class*='breadcrumb'] a")
    d["category"] = " > ".join(c.get_text(strip=True) for c in cr[-3:]) if cr else ""
    return d

def scrape_amazon(soup, url):
    d = {"platform":"Amazon","url":url}
    d["title"] = extract_text(soup, ["#productTitle","h1#title span","h1"])
    pe = soup.select_one(".a-price .a-offscreen,#priceblock_ourprice,.a-price-whole")
    d["price"] = pe.get_text(strip=True)[:20] if pe else ""
    d["image_count"] = count_images(soup)
    bullets = [li.get_text(strip=True) for li in soup.select("#feature-bullets li span.a-list-item,#feature-bullets li") if 5 < len(li.get_text(strip=True)) < 300]
    d["bullet_points"] = "\n".join(bullets)
    d["usp_count"] = len(bullets)
    d["description"] = extract_text(soup, ["#productDescription","#aplus_feature_div",".aplus-v2"])
    d["selling_copy"] = d["bullet_points"]
    try: d["rating"] = float(re.search(r"[\d.]+", soup.select_one("#acrPopover .a-icon-alt,[data-hook='rating-out-of-text']").get_text()).group())
    except: d["rating"] = None
    try: d["review_count"] = int(re.search(r"[\d,]+", soup.select_one("#acrCustomerReviewText").get_text()).group().replace(",",""))
    except: d["review_count"] = 0
    d["facet_count"] = min(len(soup.select("#productDetails_techSpec_section_1 tr,.prodDetTable tr,#detailBullets li")), 20)
    d["brand"] = extract_text(soup, ["#bylineInfo",".po-brand .a-span9"])
    cr = soup.select("#wayfinding-breadcrumbs_feature_div li a")
    d["category"] = " > ".join(c.get_text(strip=True) for c in cr[:3])
    return d

def scrape_generic(soup, url):
    d = {"platform":urlparse(url).netloc,"url":url}
    d["title"] = extract_text(soup, ["h1","[class*='product-title']","[class*='product-name']"])
    pe = soup.select_one("[class*='price'],.price")
    d["price"] = pe.get_text(strip=True)[:20] if pe else ""
    d["image_count"] = count_images(soup)
    texts = [t.get_text(strip=True) for t in soup.select("p,li,dd,[class*='description']") if 20 < len(t.get_text(strip=True)) < 500]
    d["description"] = "\n".join(texts)[:1500]
    d["selling_copy"] = "\n".join(texts)[:800]
    d["bullet_points"] = "\n".join(t for t in texts if len(t) < 200)[:10]
    d["usp_count"] = min(len([t for t in texts if len(t) < 200]), 6)
    d["facet_count"] = len(soup.select("table tr,dl dt,[class*='spec'] tr"))
    d["rating"], d["review_count"], d["brand"], d["category"] = None, 0, "", ""
    return d

def scrape_url(url):
    domain = urlparse(url).netloc.lower()
    soup = smart_fetch(url)
    if "diy.com" in domain: return scrape_bq(soup, url)
    if "amazon" in domain: return scrape_amazon(soup, url)
    return scrape_generic(soup, url)

def find_competitors_google(listing, n=5):
    q = f'{listing.get("title","")[:40]} {listing.get("category","").split(">")[-1].strip()}'.strip()
    try:
        r = requests.get(f"https://www.google.co.uk/search?q={quote_plus(q)}&num=10", headers=HEADERS, timeout=10)
        soup = BeautifulSoup(r.text, "html.parser")
        my_path = urlparse(listing.get("url","")).path
        urls, seen = [], set()
        for a in soup.select("a[href]"):
            h = a["href"]
            actual = h.split("/url?q=")[1].split("&")[0] if "/url?q=" in h else (h if h.startswith("http") and "google" not in h else None)
            if actual and urlparse(actual).path != my_path and any(d in actual for d in ["diy.com/departments","amazon.co.uk/dp","amazon.co.uk/gp","screwfix.com/p","wickes.co.uk","toolstation.com"]):
                key = urlparse(actual).path
                if key not in seen: seen.add(key); urls.append(actual)
        return urls[:n]
    except Exception as e:
        log.warning(f"Google search failed: {e}")
        return []

# Scoring
def idf(N, df): return math.log((N-df+0.5)/(df+0.5)+1) if df > 0 else 0
def bm25(tf, dl, adl, k1=1.5, b=0.75): return (tf*(k1+1))/(tf+k1*(1-b+b*(dl/max(adl,1)))) if tf > 0 else 0
def all_tokens(l): return tokenize(" ".join(l.get(k,"") for k in ["title","description","bullet_points","selling_copy"]))

def score_search(listing, all_l):
    sets = [set(all_tokens(l)) for l in all_l]
    N = max(len(all_l),1)
    toks = all_tokens(listing); uniq = set(toks); dl = len(toks)
    adl = sum(len(all_tokens(l)) for l in all_l)/N
    ts = {}
    for t in uniq:
        df = sum(1 for s in sets if t in s); i = idf(N,df)
        ts[t] = {"idf":round(i,3),"tf":toks.count(t),"df":df,"bm25":round(i*bm25(toks.count(t),dl,adl),3)}
    total = sum(v["bm25"] for v in ts.values()); mx = len(uniq)*3
    return {"score":round(min(total/mx,1),4) if mx>0 else 0, "term_scores":dict(sorted(ts.items(),key=lambda x:-x[1]["bm25"])[:25]), "unique_term_count":len(uniq)}

def score_quality(listing):
    fields = {"title_words":len(tokenize(listing.get("title",""))),"body_chars":len(listing.get("description","")),"selling_chars":len(listing.get("selling_copy","")),"usps":listing.get("usp_count",0),"images":listing.get("image_count",0),"facets":listing.get("facet_count",0)}
    q = 1.0; bd = {}
    for k,c in FIELD_THRESHOLDS.items():
        v = fields.get(k,0); r = min(v/c["ideal"],1); q *= max(r,0.001)**c["weight"]
        bd[k] = {"value":v,"ideal":c["ideal"],"ratio":round(r,3),"label":c["label"]}
    return {"score":round(q,4),"breakdown":bd}

def score_perf(listing):
    rc = listing.get("review_count",0) or 0; rt = listing.get("rating") or 0
    ev = rc*50; ep = round(rc*1.5); oc = ep/ev if ev>0 else 0
    bc = (ev*oc+BAYES_M*CAT_CONV)/(ev+BAYES_M)
    br = (rc*(rt/5)+BAYES_M*(CAT_STARS/5))/(rc+BAYES_M) if rt and rc else CAT_STARS/5
    P = PERF_W["conv"]*min(bc*10,1)+PERF_W["reviews"]*br+PERF_W["velocity"]*0.3+PERF_W["returns"]*0.96
    return {"score":round(min(P,1),4),"bayes_conv":round(bc,4),"bayes_review":round(br,4),"velocity":0.3,"ret_factor":0.96}

def calc_R(S,Q,P): return round(MASTER_W["S"]*S+MASTER_W["Q"]*Q+MASTER_W["P"]*P,4)

def keyword_gaps(my, comps):
    mt = set(all_tokens(my)); cf = {}
    for c in comps:
        for t in set(all_tokens(c)): cf[t] = cf.get(t,0)+1
    gaps = sorted([{"term":t,"used_by":c,"total":len(comps)} for t,c in cf.items() if t not in mt and c>=2], key=lambda x:-x["used_by"])
    strengths = [{"term":t,"unique":True} for t in mt if cf.get(t,0)==0]
    return {"gaps":gaps[:15],"strengths":strengths[:10]}

def gen_recs(scores, listing, comps, kw):
    recs = []; qb = scores["quality"]["breakdown"]
    if qb["usps"]["ratio"]<1: recs.append({"p":"HIGH","t":f"Fill all 6 USPs ({qb['usps']['value']} now). Biggest quality lift — multiplicative scoring collapses Q if any field empty."})
    if qb["selling_chars"]["ratio"]<0.5: recs.append({"p":"HIGH","t":f"Selling Copy thin ({qb['selling_chars']['value']} chars, need 400+). Must differ from Body Copy."})
    if qb["body_chars"]["ratio"]<0.6: recs.append({"p":"HIGH","t":f"Body Copy needs expanding ({qb['body_chars']['value']} chars, aim 500+)."})
    if qb["images"]["ratio"]<1: recs.append({"p":"HIGH","t":f"Add images ({qb['images']['value']} of 6). Cutout + lifestyle + infographic."})
    if qb["facets"]["ratio"]<0.75: recs.append({"p":"MED","t":f"More facets ({qb['facets']['value']} of 8). Missing = invisible when filtered."})
    if qb["title_words"]["ratio"]<0.7: recs.append({"p":"MED","t":f"Short title ({qb['title_words']['value']} words). Use Brand+Product+Attribute+Type."})
    if kw["gaps"]: recs.append({"p":"HIGH","t":f"Keyword gaps: {', '.join(g['term'] for g in kw['gaps'][:5])} — competitors use, you don't."})
    if kw["strengths"]: recs.append({"p":"INFO","t":f"Unique keywords: {', '.join(s['term'] for s in kw['strengths'][:5])} — max IDF, protect."})
    if comps:
        aq = sum(c.get("_q",0) for c in comps)/len(comps)
        if scores["quality"]["score"]<aq: recs.append({"p":"HIGH","t":f"Quality ({scores['quality']['score']*100:.0f}%) below competitor avg ({aq*100:.0f}%)."})
    if (listing.get("review_count") or 0)<20: recs.append({"p":"MED","t":f"Low reviews ({listing.get('review_count',0)}). Need 50+ for algorithm trust."})
    return recs

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/status")
def api_status(): return jsonify({"playwright":HAS_PLAYWRIGHT})

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.json; url = data.get("url","").strip()
    comp_urls = [u.strip() for u in data.get("competitor_urls",[]) if u.strip()]
    manual = data.get("manual_data")
    if not url and not manual: return jsonify({"error":"No URL provided"}),400

    steps = []; step = lambda m: (steps.append({"time":time.strftime("%H:%M:%S"),"msg":m}), log.info(m))
    try:
        if manual:
            step("Using manual data..."); my = manual; my["url"] = url; my["platform"] = "Manual"
        else:
            step(f"Scraping: {url[:70]}...")
            if needs_js(url): step("JS site → headless browser...")
            my = scrape_url(url)
            step(f'Found: "{my.get("title","?")[:50]}" — {my.get("image_count",0)} imgs, {my.get("review_count",0)} reviews')

        if not comp_urls:
            step("Finding competitors..."); comp_urls = find_competitors_google(my)
            step(f"Found {len(comp_urls)} competitor URLs")

        comps = []
        if comp_urls:
            step(f"Scraping {len(comp_urls)} competitors...")
            def sc(u):
                try: return scrape_url(u)
                except: return None
            with ThreadPoolExecutor(max_workers=3) as ex:
                for f in as_completed({ex.submit(sc,u):u for u in comp_urls[:6]}):
                    r = f.result()
                    if r: comps.append(r); step(f'  → "{r.get("title","")[:40]}" ({r.get("platform","")})')
                    else: step("  → Failed one competitor")

        step("Scoring all listings...")
        all_l = [my]+comps
        ms = score_search(my,all_l); mq = score_quality(my); mp = score_perf(my)
        mR = calc_R(ms["score"],mq["score"],mp["score"])
        my_scores = {"search":ms,"quality":mq,"performance":mp,"R":mR}

        for c in comps:
            cs=score_search(c,all_l); cq=score_quality(c); cp=score_perf(c)
            c["_scores"]={"search":cs,"quality":cq,"performance":cp,"R":calc_R(cs["score"],cq["score"],cp["score"])}
            c["_q"]=cq["score"]

        step("Keyword gap analysis..."); kw = keyword_gaps(my, comps)
        step("Generating recommendations..."); recs = gen_recs(my_scores, my, comps, kw)

        ranked = [{"listing":my,"scores":my_scores,"is_yours":True}]
        for c in comps: ranked.append({"listing":c,"scores":c.pop("_scores"),"is_yours":False})
        ranked.sort(key=lambda x:-x["scores"]["R"])
        my_rank = next(i+1 for i,x in enumerate(ranked) if x["is_yours"])
        step(f"Done! R={mR*100:.1f}% — Rank {my_rank}/{len(ranked)}")

        return jsonify({
            "success":True, "listing":my, "scores":my_scores,
            "competitors":[{"listing":{k:v for k,v in c.items() if not k.startswith("_")},"scores":ranked[i+1]["scores"] if i+1<len(ranked) else {}} for i,c in enumerate(comps)],
            "leaderboard":[{"title":x["listing"].get("title","")[:60],"brand":x["listing"].get("brand",""),"platform":x["listing"].get("platform",""),"price":x["listing"].get("price",""),"is_yours":x["is_yours"],"R":x["scores"]["R"],"S":x["scores"]["search"]["score"],"Q":x["scores"]["quality"]["score"],"P":x["scores"]["performance"]["score"]} for x in ranked],
            "my_rank":my_rank,"total":len(ranked),"keywords":kw,"recommendations":recs,"steps":steps,
        })
    except Exception as e:
        step(f"Error: {e}"); return jsonify({"error":str(e),"steps":steps}),500

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("RAILWAY_ENVIRONMENT") is None
    print(f"\n  Playwright: {'✓' if HAS_PLAYWRIGHT else '✗ run: pip install playwright && playwright install chromium'}")
    print(f"  Open: http://localhost:{port}\n")
    app.run(debug=debug, host="0.0.0.0", port=port)
