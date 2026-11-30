from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();root=Path(a.root);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    anns=list(root.rglob('bdd100k_labels_images_val.json'))+list(root.rglob('det_v2_val_release.json'))
    images=[p for p in root.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png'}]
    preds=[p for p in root.rglob('*.json') if 'pred' in p.name.lower() or 'detect' in p.name.lower()]
    ok=bool(anns and images and preds)
    result={'experiment':8,'status':'available' if ok else 'not_available','root':str(root),'annotation_candidates':[{'path':str(p.relative_to(root)),'sha256':sha256(p),'bytes':p.stat().st_size} for p in anns[:10]],'image_count':len(images),'prediction_candidates':[str(p.relative_to(root)) for p in preds[:20]],'required_protocol':'sequence-disjoint train/development/calibration/test split; point and greedy-NMS metrics; matched outer calibration.'}
    out.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
