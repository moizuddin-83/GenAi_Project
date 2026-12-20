"""Build site/app/index.html from shell.html + pipeline.js + ui.js."""
from pathlib import Path
here = Path(__file__).parent
shell = (here / "shell.html").read_text(encoding="utf-8")
pipe = (here / "pipeline.js").read_text(encoding="utf-8")
ui = (here / "ui.js").read_text(encoding="utf-8")
assert "</script" not in pipe + ui
out = shell.replace("/*PIPELINE*/", pipe.strip()).replace("/*UI*/", ui.strip())
(here / "index.html").write_text(out, encoding="utf-8", newline="\n")
print("index.html", len(out.encode()), "bytes")
