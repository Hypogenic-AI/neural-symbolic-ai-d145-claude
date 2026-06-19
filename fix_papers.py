import os, time, requests, feedparser
HEAD={"User-Agent":"Mozilla/5.0 research-resource-finder"}
API="https://export.arxiv.org/api/query"

# Direct known arXiv IDs (most reliable)
BY_ID = {
    "semantic_loss_symbolic_knowledge": "1711.11157",
    "logic_tensor_networks": "2012.13635",
    "neurosymbolic_ai_3rd_wave": "2012.05876",
    "neurosymbolic_ai_2024_systematic_review": "2501.05435",
    "interpretable_nesy_concept_reasoning_dcr": "2304.14068",
}
# Title-field searches for ones whose ID I'm unsure of
BY_TITLE = {
    "scallop_neurosymbolic_programming": 'ti:"Scallop" AND ti:"Neurosymbolic Programming"',
    "road_generalizable_nesy_foundation_models": 'ti:"Generalizable Neuro-Symbolic Learning" AND ti:"Foundation Models"',
}

def dl(fname, pdf_url, title):
    out=f"papers/{fname}.pdf"
    pr=requests.get(pdf_url, headers=HEAD, timeout=120)
    if pr.status_code==200 and len(pr.content)>20000:
        open(out,"wb").write(pr.content)
        print("OK ", fname, "<-", title[:55], "|", len(pr.content)//1024,"KB"); return True
    print("FAIL", fname, pr.status_code); return False

for fname, aid in BY_ID.items():
    try:
        r=requests.get(API, params={"id_list":aid}, headers=HEAD, timeout=60)
        e=feedparser.parse(r.text).entries[0]
        url=next((l.href for l in e.links if l.get("type")=="application/pdf"), e.id.replace("abs","pdf"))
        if not url.endswith(".pdf"): url+=".pdf"
        dl(fname, url, e.title)
    except Exception as ex: print("ERR", fname, ex)
    time.sleep(3)

for fname, q in BY_TITLE.items():
    try:
        r=requests.get(API, params={"search_query":q,"max_results":3,"sortBy":"relevance"}, headers=HEAD, timeout=60)
        ents=feedparser.parse(r.text).entries
        if not ents: print("MISS", fname, q); continue
        e=ents[0]
        url=next((l.href for l in e.links if l.get("type")=="application/pdf"), e.id.replace("abs","pdf"))
        if not url.endswith(".pdf"): url+=".pdf"
        dl(fname, url, e.title)
    except Exception as ex: print("ERR", fname, ex)
    time.sleep(3)
print("DONE")
