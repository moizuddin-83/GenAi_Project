import json, sys
s = open("index.src.html", encoding="utf-8").read()
reps = json.load(open(sys.argv[1], encoding="utf-8")) if len(sys.argv) > 1 else []
for a, b in reps:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open("index.src.html", "w", encoding="utf-8").write(s)
data = {"demo": json.load(open("demo_data.json", encoding="utf-8")), "papers": json.load(open("papers.json", encoding="utf-8")), "curves": json.load(open("curves.json", encoding="utf-8"))}
js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
open("index.html", "w", encoding="utf-8").write(s.replace("__DATA__", js))
print("built", len(s))
