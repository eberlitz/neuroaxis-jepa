#!/usr/bin/env python3
"""Build license-clean (CC BY 4.0, coco_id == None) grammatical noun/attribute/relation
tables from Visual Genome JSON scene-graph annotations for M146-2 v3 ARO counterfactuals.

NEVER touches Visual Genome raw image pixels (mixed Flickr licenses & 47.6% COCO overlap).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

WORD_RE = re.compile(r"^[a-z]{3,16}$")

COLOR_SET = {
    "red", "blue", "green", "yellow", "black", "white", "brown", "orange",
    "pink", "purple", "gray", "silver", "gold", "tan", "beige", "maroon",
    "navy", "blonde", "blond", "dark", "light",
}
SIZE_SET = {
    "large", "small", "big", "tiny", "tall", "short", "long", "wide",
    "narrow", "huge", "little", "giant", "thick", "thin", "young", "old",
}
MAT_SET = {
    "wooden", "wood", "metal", "metallic", "plastic", "glass", "stone",
    "brick", "leather", "paper", "ceramic", "fabric", "steel", "silver",
    "golden", "concrete", "cotton", "denim",
}
STATE_SET = {
    "open", "closed", "empty", "full", "wet", "dry", "clean", "dirty",
    "broken", "bent", "shiny", "fluffy", "blurry", "parked", "standing",
    "sitting", "lying", "smiling", "sleeping", "flying", "running", "walking",
}
BAD_NOUNS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "image", "photo", "picture", "view", "background", "foreground", "side",
    "front", "back", "left", "right", "top", "bottom", "middle", "center",
    "part", "area", "spot", "piece", "pair", "kind", "type", "sort", "thing",
    "one", "two", "three", "four", "five", "lot", "bit", "way", "time", "day",
}
BAD_PREDS = {
    "of", "is", "are", "has", "have", "with", "and", "a", "an", "the",
    "wearing a", "holding a", "on a", "in a", "to", "for", "from",
}


def norm_word(w: str) -> str:
    w = w.strip().lower()
    if w == "grey":
        return "gray"
    if w == "blond":
        return "blonde"
    return w


def attr_group(a: str) -> str | None:
    if a in COLOR_SET:
        return "color"
    if a in SIZE_SET:
        return "size"
    if a in MAT_SET:
        return "material"
    if a in STATE_SET:
        return "state"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vg-dir", type=Path, default=Path("data/train/visual_genome"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/vg_grammatical_tables.json"))
    args = ap.parse_args()

    img_data = json.loads((args.vg_dir / "image_data.json").read_text(encoding="utf-8"))
    allowed_ids = {
        int(row["image_id"])
        for row in img_data
        if row.get("coco_id") is None and row.get("image_id") is not None
    }
    print(f"[vg] image_data={len(img_data)} | non-COCO allowed={len(allowed_ids)}")

    # 1. Attributes -> noun counts & noun -> compatible attributes by group
    attrs_raw = json.loads((args.vg_dir / "attributes.json").read_text(encoding="utf-8"))
    noun_counts: Counter[str] = Counter()
    noun_attr_grp: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    global_grp: dict[str, Counter[str]] = defaultdict(Counter)

    for entry in attrs_raw:
        if int(entry.get("image_id", -1)) not in allowed_ids:
            continue
        for obj in entry.get("attributes", []):
            names = obj.get("names") or []
            alist = obj.get("attributes") or []
            if not names:
                continue
            n = norm_word(str(names[0]).split()[-1])
            if not WORD_RE.match(n) or n in BAD_NOUNS:
                continue
            noun_counts[n] += 1
            for a_raw in alist:
                a = norm_word(str(a_raw))
                if not WORD_RE.match(a):
                    continue
                grp = attr_group(a)
                if grp is not None:
                    noun_attr_grp[n][grp][a] += 1
                    global_grp[grp][a] += 1

    # 2. Relationships -> predicate counts, (subj, pred) -> obj, (pred, obj) -> subj, (subj, obj) -> pred
    rels_raw = json.loads((args.vg_dir / "relationships.json").read_text(encoding="utf-8"))
    pred_counts: Counter[str] = Counter()
    subj_obj_preds: dict[str, Counter[str]] = defaultdict(Counter)
    subj_pred_objs: dict[str, Counter[str]] = defaultdict(Counter)
    noun_role_counts: Counter[str] = Counter()

    for entry in rels_raw:
        if int(entry.get("image_id", -1)) not in allowed_ids:
            continue
        for r in entry.get("relationships", []):
            pred = " ".join(str(r.get("predicate", "")).strip().lower().split())
            if not pred or pred in BAD_PREDS or len(pred) > 22 or not re.match(r"^[a-z ]+$", pred):
                continue
            s_names = r.get("subject", {}).get("names") or [r.get("subject", {}).get("name", "")]
            o_names = r.get("object", {}).get("names") or [r.get("object", {}).get("name", "")]
            sn = norm_word(str(s_names[0]).split()[-1]) if s_names and s_names[0] else ""
            on = norm_word(str(o_names[0]).split()[-1]) if o_names and o_names[0] else ""
            if not (WORD_RE.match(sn) and WORD_RE.match(on)) or sn in BAD_NOUNS or on in BAD_NOUNS or sn == on:
                continue
            pred_counts[pred] += 1
            noun_counts[sn] += 1
            noun_counts[on] += 1
            noun_role_counts[sn] += 1
            noun_role_counts[on] += 1
            subj_obj_preds[f"{sn}|{on}"][pred] += 1
            subj_pred_objs[f"{sn}|{pred}"][on] += 1

    # Compact verified vocabularies
    valid_nouns = [n for n, c in noun_counts.most_common(1200) if c >= 25]
    valid_noun_set = set(valid_nouns)
    noun_to_attrs: dict[str, dict[str, list[str]]] = {}
    for n in valid_nouns:
        grps = {}
        for grp, ctr in noun_attr_grp[n].items():
            vals = [a for a, c in ctr.most_common(16) if c >= 3]
            if len(vals) >= 2:
                grps[grp] = vals
        if grps:
            noun_to_attrs[n] = grps

    # Group similar nouns (by shared frequent attribute/relation stats? simple: top object buckets + coarse hypernyms)
    top_preds = [p for p, c in pred_counts.most_common(120) if c >= 40]
    pred_alt_map: dict[str, list[str]] = defaultdict(list)
    for k, ctr in subj_obj_preds.items():
        if sum(ctr.values()) < 8:
            continue
        ps = [p for p, c in ctr.most_common(6) if c >= 2 and p in top_preds]
        if len(ps) >= 2:
            for p in ps:
                for q in ps:
                    if q != p and q not in pred_alt_map[p]:
                        pred_alt_map[p].append(q)

    # Noun -> compatible replacement nouns (same (subj, pred) context -> slot fillers!)
    noun_alts_ctr: dict[str, Counter[str]] = defaultdict(Counter)
    for _sp, ctr in subj_pred_objs.items():
        objs = [o for o, c in ctr.most_common(12) if c >= 2 and o in valid_noun_set]
        if len(objs) < 2:
            continue
        for o in objs:
            for o2 in objs:
                if o2 != o:
                    noun_alts_ctr[o][o2] += 1
    noun_to_alts = {
        n: [o for o, _ in ctr.most_common(20)]
        for n, ctr in noun_alts_ctr.items()
        if n in valid_noun_set and len(ctr) >= 3
    }

    # Global safe attribute groups
    global_attrs = {g: [a for a, c in ctr.most_common(30) if c >= 10] for g, ctr in global_grp.items()}

    out_obj = {
        "source": "Visual Genome JSON annotations (CC BY 4.0, coco_id == None, 0 raw pixels)",
        "n_allowed_images": len(allowed_ids),
        "valid_nouns": valid_nouns,
        "valid_adjs": sorted({a for vals in global_attrs.values() for a in vals}),
        "attr_groups": global_attrs,
        "noun_to_attrs": noun_to_attrs,
        "noun_to_alts": noun_to_alts,
        "top_preds": top_preds,
        "pred_alts": {k: v[:10] for k, v in pred_alt_map.items() if len(v) >= 1},
    }
    args.out.write_text(json.dumps(out_obj, separators=(",", ":")), encoding="utf-8")
    print(
        f"[done] wrote {args.out} ({args.out.stat().st_size/1024:.1f} KiB) | "
        f"nouns={len(valid_nouns)} noun_to_attrs={len(noun_to_attrs)} noun_to_alts={len(noun_to_alts)} "
        f"preds={len(top_preds)} pred_alts={len(out_obj['pred_alts'])}"
    )


if __name__ == "__main__":
    main()
