import os, time, urllib.parse, requests, feedparser

TARGETS = [
    ("deepproblog_neural_probabilistic_logic", "DeepProbLog Neural Probabilistic Logic Programming"),
    ("semantic_loss_symbolic_knowledge", "A Semantic Loss Function for Deep Learning with Symbolic Knowledge"),
    ("logic_tensor_networks", "Logic Tensor Networks Badreddine Garcez Serafini Real Logic"),
    ("scallop_neurosymbolic_programming", "Scallop A Language for Neurosymbolic Programming"),
    ("neurasp_neural_answer_set_programming", "NeurASP Embracing Neural Networks into Answer Set Programming"),
    ("neural_logic_machines", "Neural Logic Machines Dong Mao"),
    ("ns_cl_concept_learner", "Neuro-Symbolic Concept Learner Interpreting Scenes Words Sentences Natural Supervision"),
    ("satnet_differentiable_sat", "SATNet Bridging deep learning logical reasoning differentiable satisfiability solver"),
    ("dolphin_scalable_neurosymbolic", "Dolphin Programmable Framework Scalable Neurosymbolic Learning"),
    ("neurosymbolic_ai_3rd_wave", "Neurosymbolic AI the 3rd wave Garcez Lamb"),
    ("neurosymbolic_ai_2024_systematic_review", "Neuro-Symbolic AI in 2024 A Systematic Review"),
    ("road_generalizable_nesy_foundation_models", "Road to Generalizable Neuro-Symbolic Learning Foundation Models"),
    ("interpretable_nesy_concept_reasoning_dcr", "Interpretable Neural-Symbolic Concept Reasoning Deep Concept Reasoner"),
    ("fast_convoluted_story_integer_arithmetic", "Fast Convoluted Story Scaling Probabilistic Inference Integer Arithmetic"),
]

API = "https://export.arxiv.org/api/query"
HEAD = {"User-Agent": "Mozilla/5.0 research-resource-finder"}
os.makedirs("papers", exist_ok=True)
log = []
for fname, query in TARGETS:
    out = f"papers/{fname}.pdf"
    if os.path.exists(out) and os.path.getsize(out) > 20000:
        print("SKIP", fname); log.append((fname,"exists","")); continue
    try:
        params = {"search_query": f"all:{query}", "start":0, "max_results":3,
                  "sortBy":"relevance", "sortOrder":"descending"}
        r = requests.get(API, params=params, headers=HEAD, timeout=60)
        feed = feedparser.parse(r.text)
        if not feed.entries:
            print("MISS", fname); log.append((fname,"MISS",query)); continue
        e = feed.entries[0]
        pdf_url = None
        for link in e.links:
            if link.get("type")=="application/pdf": pdf_url = link.href
        if not pdf_url:
            pdf_url = e.id.replace("abs","pdf")
        if not pdf_url.endswith(".pdf"): pdf_url += ".pdf"
        pr = requests.get(pdf_url, headers=HEAD, timeout=120)
        if pr.status_code==200 and len(pr.content)>20000:
            with open(out,"wb") as f: f.write(pr.content)
            print("OK ", fname, "<-", e.title[:55], "|", len(pr.content)//1024,"KB")
            log.append((fname, e.id, e.title))
        else:
            print("FAIL dl", fname, pr.status_code); log.append((fname,"FAILDL",pdf_url))
    except Exception as ex:
        print("ERR", fname, ex); log.append((fname,"ERR",str(ex)))
    time.sleep(3)

with open("papers/_download_log.txt","w") as f:
    for row in log: f.write(" | ".join(str(x) for x in row)+"\n")
print("DONE")
