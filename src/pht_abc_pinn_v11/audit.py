"""v11 experiments 8-10 audits: real-data gate, manifest, path/secret scans."""
from __future__ import annotations
from pathlib import Path
import os,re
from .common import sha256,dump_json
SECRET_PATTERNS=(r"gh[pousr]_[A-Za-z0-9_]{20,}",r"AKIA[0-9A-Z]{16}",r"-----BEGIN (?:RSA|EC|OPENSSH) PRIVATE KEY-----")
PATH_PATTERNS=(r"[A-Za-z]:\\Users\\[^\\\s]+",r"/home/[^/\s]+",r"/mnt/[A-Za-z]/")
def generate_manifest(root):
    root=Path(root);items=[]
    for p in sorted(root.rglob("*")):
        if not p.is_file():continue
        rel=p.relative_to(root)
        if any(x in rel.parts for x in (".git","__pycache__","results")):continue
        if rel.name == "SOURCE_MANIFEST.sha256" or rel.name == "CI_VERIFICATION.json" or rel.name.endswith("Verification_Summary.json"):continue
        if p.suffix in (".pyc",):continue
        items.append((sha256(p),str(rel).replace("\\","/")))
    text="\n".join(f"{h}  {r}" for h,r in items)+"\n";(root/"SOURCE_MANIFEST.sha256").write_text(text,encoding="utf-8");return items
def scan(root):
    root=Path(root);secret=[];paths=[]
    for p in root.rglob("*"):
        if not p.is_file() or p.stat().st_size>2_000_000 or any(x in p.parts for x in (".git","results","data","private_artifacts")):continue
        try:t=p.read_text(encoding="utf-8")
        except Exception:continue
        if p.name == "audit.py":
            continue
        for pat in SECRET_PATTERNS:
            if re.search(pat,t):secret.append({"file":str(p.relative_to(root)),"pattern":pat})
        # Local paths are allowed in frozen historical logs, but not current source/docs.
        if "research_history" not in p.parts:
            for pat in PATH_PATTERNS:
                if re.search(pat,t):paths.append({"file":str(p.relative_to(root)),"pattern":pat})
    return secret,paths
def data_gate():
    cmapss=os.environ.get("CMAPSS_ROOT","");bdd=os.environ.get("BDD100K_ROOT","")
    c_ok=bool(cmapss and (Path(cmapss)/"train_FD001.txt").exists())
    b_candidates=("bdd100k_labels_images_val.json","det_v2_val_release.json")
    b_ok=bool(bdd and any((Path(bdd)/x).exists() for x in b_candidates))
    return {"experiment_1_cmapss":{"status":"available" if c_ok else "not_available","path":cmapss or None},"experiment_8_bdd100k":{"status":"available" if b_ok else "not_available","path":bdd or None},"scope":"Real-data experiments execute only when an approved local dataset root is supplied."}
def run_audit(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);items=generate_manifest(root);secret,paths=scan(root);gate=data_gate()
    result={"experiment":9,"name":"reproducibility_audit","manifest_files":len(items),"manifest_sha256":sha256(root/"SOURCE_MANIFEST.sha256"),"secret_findings":secret,"current_path_findings":paths,"data_gate":gate}
    dump_json(out/"summary.json",result);return result
