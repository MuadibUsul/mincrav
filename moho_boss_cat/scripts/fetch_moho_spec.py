import urllib.request
import re

urls = [
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFhoxRaU-vxnAckVcQnlVsNHCXxJvEuxNvfz-egoGVt_wx9eOkbhml3MI-PruGjSGTtP4wyeZ6gWT0pazJgJmktmUrD5jwVoqrLj9lv6rGJtK0YVtSVEF5DkqU_cpPBeElT57J8s6jEoQ==",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEjf9KB7u4rwasRQfrwvaOgpQb7G9W3lFloBrwlmksyZzqWCTMd3YvGToVmzs_c2vNkj7hjB3Qc5zM6S8W2i54OvEvA07N1eOtW5xTHDV3s4zWQIaxZA_QZcRXcwQyQlRaKhjx1kAO1hg==",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEAmVXQSsc_b8YTH6fVDVYRwCHVzF2k1XQ3loRuRXpu1vW7-IDYicXCFLKLi3OvWS-k54mfga-csWWne9TH-ARKsGRHEMleyabviZAKTFriyWcPAVYWWVw3TSZa_9VDAm2EeQ0WCpL-nA==",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFg-ujL0uf6v3lz6DMbLczfm2C-u4ZHPvnzjK8dQOIfDIQMiTEvvAfcSIxZhng0z7xH6lrLfYkRwUjD1kTq3I6ow-lqrbrCHanSQTkKpflC6khvyCxaqk7yfRchE8-kTkjS5lgk1wcSxg==",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEoAIumJGM86dB3PNkZLfRhfOALKlOYXbO7g1NlklTpbEULSO-wAkN-zctYg5UmgI4y8J8eKNr40lgB5v7W7RD_7xZUb61bXEDLiCfknYynpHoV0ZB-haGk84oECCSBWboWJzeV5jbhSg==",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFkJ3Bg1axLM__s8E6oTE2EPnkwvW7S_HSB0HGvLh8yBcF6UmjKrQeW4mLy7I-1ULSjh9sx6wdVCcVWjHfuth4jXKPXSMFK--5JgFCqRmjiTXohXgxlNM42mJ5XwuOJS41HEQJCNHVAgWQbZnbPIx_zeY-OG_9lcA==",
]

seen = set()
for i, u in enumerate(urls):
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as r:
            final = r.geturl()
            if final in seen:
                continue
            seen.add(final)
            html = r.read().decode("utf-8", errors="ignore")
            print(f"\n================ [{i}] {final} (len={len(html)}) ================")
            codes = re.findall(r"<code>(.*?)</code>", html, re.S)
            for ci, c in enumerate(codes):
                txt = re.sub(r"<[^>]+>", "", c).replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
                if any(k in txt for k in ["lm_mohodoc", "ImageLayer", "BoneLayer", "project_data", "keyframes", "script"]):
                    print(f"--- CODE {ci} ---")
                    print(txt[:2500])
            # Also search raw JSON-like snippets outside code tags
            for m in re.finditer(r'\{[^{}]{0,400}"mime_type"\s*:\s*"application/x-vnd\.lm_mohodoc".{0,2000}', html, re.S):
                txt = re.sub(r"<[^>]+>", "", m.group(0)).replace("&quot;", '"')
                print("--- MATCH ---")
                print(txt[:2000])
                break
    except Exception as e:
        print(f"Err {i}: {e}")
