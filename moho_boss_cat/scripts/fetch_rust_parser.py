import urllib.request
import re

urls = [
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHz8DBf8Pg2t8vCdDvccLWXtxWxZMvVe1UZ1rTyWPv1QsZypfiwIp_vbD8NIWEzvuHoeKDR9ksn2dNmcluLftjs5O6ZazdjIndNeyunUdkfWeBTOOO3yXAfD1bbpXRn0wrM6jgZgXegeWxR7q3Ta0LOCoaD",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF3eTgiQCTjxY3viZn2cSwwpv16krUsCK5rLP9QROQcyy5ALOspHhvVHtMFKiXMLMX0FtBXweS1OfLPJg9qEneXyxoXXBKgMCjFoayA6fBwHWBU0YWd-nnB4fULgkgP0giedd--nA==",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEnm1Q-sf9rlM6Yp2EtJSbHxj3KoHLT1HOeHksekRksIX-i9P8GxWXQnwh0UTalMR-c7JqjjQKv9AOm6ahBjr0I8dkU2qZSqxe5sUp5YtDvTs-UzN7KIpaE6vYLk3e1Mj-qgtv9BA==",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGXqH6FNL6eYVXcABWlH2c7bEmUOr0sreJEJuadnux3j8V8TLVGHtVentU_oIh9_2HYK7PANjOp5RpUhxBpyLfyTl3BDrqRq54iBFy21MqFFIT--mNZBFgaxzOTDna7qHzLc8U7ILMpFaZBPB3YIJvoxaU=",
]

for i, u in enumerate(urls):
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as r:
            final = r.geturl()
            print(f"[{i}] -> {final}")
            # If github repo page, fetch raw README or src files!
            m = re.match(r"https://github\.com/([^/]+/[^/#?]+)", final)
            if m:
                repo = m.group(1)
                for br in ["main", "master"]:
                    try:
                        raw_readme = f"https://raw.githubusercontent.com/{repo}/{br}/README.md"
                        txt = urllib.request.urlopen(raw_readme, timeout=8).read().decode("utf-8", errors="ignore")
                        print(f"  README ({br}):\n", txt[:1500])
                        break
                    except Exception:
                        pass
            html = r.read().decode("utf-8", errors="ignore")
            # Print file names listed in GitHub repo view
            files = re.findall(r'href="/[^/]+/[^/]+/(?:blob|tree)/[^"]+"', html)
            for f in sorted(set(files))[:30]:
                print(" ", f)
    except Exception as e:
        print(f"Err {i}: {e}")
