"""Fill report/report.template.md with the numbers in eval/results.json, then build report.docx and report.pdf."""
import json
import os
import re
import subprocess

r = json.load(open("eval/results.json"))
log = json.load(open("weights/train_log.json"))
cfg = json.load(open("weights/config.json", encoding="utf-8"))
rows = []
for k, v in r["drone"].items():
    a, b = v["tinyllm"], v["regex"]
    rows.append(f"| {k} | {a['n']} | **{a['exact']:.0%}** | {b['exact']:.0%} | {a['valid']:.0%} |")
fails = [f"\"{t}\" gave `{o}` instead of `{g}`" for s in ("handwritten EN", "handwritten TR")
         for t, g, o in r["drone"][s]["tinyllm"]["fails"]]
note = ("The tiny LM's mistakes on the handwritten set: " + "; ".join(fails) +
        ". It comes from a phrasing the training templates never contained (\"come back down\").") if fails else ""
sitl = json.load(open("eval/sitl_results.json", encoding="utf-8"))
srows = ["| Sentence | Tiny LM plan | Time | Path error mean / max | Result |", "|---|---|---:|---:|---|"]
for x in sitl["results"]:
    srows.append(f"| {x['command']} | `{x['tiny_lm']}` | {x['seconds']:.0f} s | {x['path_error_mean_m']} / {x['path_error_max_m']} m | "
                 f"{'**success**' if x['success'] else 'fail'} |")
vals = dict(
    sitl_table="\n".join(srows), sitl_runs=sitl["runs"], sitl_success=sitl["success"], sitl_mean=sitl["mean_path_error_m"],
    sitl_version=sitl.get("version", "4.6.3"),
    ft_steps=log.get("finetune", {}).get("steps", 0) + log.get("finetune", {}).get("steps2", 0)
    + log.get("finetune2", {}).get("steps", 0),
    ft_minutes=round((log.get("finetune", {}).get("seconds", 0) + log.get("finetune", {}).get("seconds2", 0)
                      + log.get("finetune2", {}).get("seconds", 0)) / 60),
    vocab=cfg["vocab_size"], params=r["params"], examples=log["examples"], steps=log["steps"],
    minutes=round(log["seconds"] / 60), fp32=r["size_kb_fp32"], int8=r["size_kb_int8"],
    sumo_ms=r["latency_ms_sumo_mean"], drone_ms=r["latency_ms_drone_median"], table="\n".join(rows),
    coach=r["coach_handwritten"], coach_n=r["coach_n"], sumo=r["sumo_agreement"], fails_note=note, hw_in=r["handwritten_in_training"], hw_unseen=r["drone"]["handwritten, unseen only"]["tinyllm"]["n"])
txt = open("report/report.template.md", encoding="utf-8").read()
for k, v in vals.items():  # only known {key} or {key:fmt} fields are replaced
    import re
    txt = re.sub(r"\{" + k + r"(?::([^}]*))?\}", lambda m: format(v, m.group(1) or ""), txt)
open("report/report.md", "w", encoding="utf-8").write(txt)
os.chdir("report")
subprocess.run(["pandoc", "report.md", "-o", "report.docx", "--resource-path=.", "--reference-doc=reference.docx"], check=True)
# narrower page margins so the report fits in about three pages
import shutil, zipfile
with zipfile.ZipFile("report.docx") as zin, zipfile.ZipFile("tmp.docx", "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "word/document.xml":
            x = data.decode("utf-8")
            x = re.sub(r"<w:pgMar [^>]*/>", "", x)
            x = x.replace("<w:sectPr />", '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/></w:sectPr>')
            if "<w:sectPr" not in x:
                x = x.replace("</w:body>", '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/></w:sectPr></w:body>')
            x = x.replace("</w:sectPr>", '<w:pgMar w:top="900" w:right="1000" w:bottom="900" w:left="1000" '
                          'w:header="400" w:footer="400" w:gutter="0"/></w:sectPr>')
            data = x.encode("utf-8")
        zout.writestr(item, data)
shutil.move("tmp.docx", "report.docx")
subprocess.run(["libreoffice", "--headless", "--convert-to", "pdf", "report.docx"], check=True, capture_output=True)
print("report.md, report.docx, report.pdf written")
