#!/usr/bin/env python3
"""M146-1 WiC supersense-aggregated scorer & WiC-shaped leak-free calibration.

Evaluates a trained ContextualTextEncoderV2 checkpoint on WiC dev with three score
components, calibrated ONLY on a leak-free internal split built with WiC's published
construction rule (Pilehvar & Camacho-Collados 2019): positives share a WordNet synset;
negatives differ in lexicographer file (supersense) and are not first-degree related.

Components (per target pair, candidate senses = all WN3.0 synsets of (lemma, POS)):
  ctx  : cosine of target-span embeddings (mask-blended)
  fine : cosine of fine-grained candidate-sense posteriors (bi-encoder)
  ss   : sum_l P1(l) * P2(l), posteriors aggregated into WordNet lexname bins

Reports plain-ctx, fine and full calibrated accuracy on WiC dev, overall AND on the
multi-lexname subset (so a single-lexname structural prior cannot carry the gate).
WiC dev labels are NEVER used for fitting anything.
"""

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


def load_trainer(path: Path):
    spec = importlib.util.spec_from_file_location("m146_trainer", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m146_trainer"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainer", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--bpe-json", type=Path, required=True)
    ap.add_argument("--ckpt-pt", type=Path, required=True)
    ap.add_argument("--meta-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--dump-components", type=Path, default=None)
    ap.add_argument("--write-meta", type=Path, default=None)
    ap.add_argument("--max-internal-pairs", type=int, default=3000)
    args = ap.parse_args()

    T = load_trainer(args.trainer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = T.RealizerBpeTokenizer(args.bpe_json)
    eval_root = args.data_root / "data" / "eval"
    wic_rows = T.load_wic_dev(eval_root / "wic")
    wic_exact, wic_grams = T.build_wic_dedup_sets(wic_rows)
    wn_dir = args.data_root / "data" / "cache" / "wordnet30"
    pt_tab = args.data_root / "data" / "train" / "wordnet_pt" / "wn-data-por.tab"
    wn = T.parse_wordnet30_and_pt(wn_dir, pt_tab, wic_exact, wic_grams)
    synsets = wn["synsets"]
    cands_nv = wn["cands_nv"]
    build_prof = wn["build_clean_profile"]

    model = T.ContextualTextEncoderV2().to(device)
    sd = torch.load(args.ckpt_pt, map_location=device, weights_only=False)
    model.load_state_dict(sd.get("model", sd))
    model.eval()

    abtt = None
    if args.meta_json and args.meta_json.is_file():
        meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
        if int(meta.get("abtt_k", 0)) > 0:
            abtt = {k: np.asarray(meta[f"abtt_{k}"], dtype=np.float32) for k in ("sent_mean", "sent_pcs", "tok_mean", "tok_pcs")}

    # ---------------- WiC-shaped leak-free internal split ----------------
    rng = random.Random(146)

    def related(a: str, b: str) -> bool:
        ra, rb = synsets[a], synsets[b]
        rel_a = set(ra["hypers"]) | set(ra["hypos"]) | set(ra["sims"])
        rel_b = set(rb["hypers"]) | set(rb["hypos"]) | set(rb["sims"])
        return b in rel_a or a in rel_b

    pos_l, neg_l = [], []
    for pool in (wn["val_unseen_nv"], wn["val_seen_nv"]):
        for lem, pcode, per_syn in pool:
            sids = list(per_syn.keys())
            for s in sids:
                if len(per_syn[s]) >= 2:
                    a, b = rng.sample(per_syn[s], 2)
                    pos_l.append((lem, pcode, a[0], a[1], b[0], b[1], True))
            for i in range(len(sids)):
                for j in range(i + 1, len(sids)):
                    s1, s2 = sids[i], sids[j]
                    if synsets[s1]["lexfn"] == synsets[s2]["lexfn"] or related(s1, s2):
                        continue
                    a = rng.choice(per_syn[s1])
                    b = rng.choice(per_syn[s2])
                    neg_l.append((lem, pcode, a[0], a[1], b[0], b[1], False))
    rng.shuffle(pos_l)
    rng.shuffle(neg_l)
    n_bal = min(len(pos_l), len(neg_l), args.max_internal_pairs // 2)
    internal = pos_l[:n_bal] + neg_l[:n_bal]
    print(f"[internal-wicshaped] pos_avail={len(pos_l)} neg_avail={len(neg_l)} used={len(internal)} (balanced)", flush=True)

    dev = [
        (r["target"], r["pos"].lower(), r["toks1"], r["idx1"], r["toks2"], r["idx2"], r["gold"])
        for r in wic_rows
    ]

    # ---------------- Encode targets & candidate profiles ----------------
    def encode_pairs(pairs):
        items = [it for _, _, t1, i1, t2, i2, _ in pairs for it in ((t1, i1), (t2, i2))]
        zu = T.encode_wic_blended(model, tok, items, device, mask_blend=0.0, abtt=None)
        zm = T.encode_wic_blended(model, tok, items, device, mask_blend=1.0, abtt=None)
        return zu, zm

    prof_idx, prof_seqs = {}, []

    def cand_info(pairs):
        out = []
        for lem, pcode, *_ in pairs:
            sids = cands_nv.get((lem.lower(), pcode.lower()), [])
            idxs, lex = [], []
            for s in sids:
                key = (s, lem.lower())
                if key not in prof_idx:
                    prof_idx[key] = len(prof_seqs)
                    prof_seqs.append([T.BOS_ID] + tok.encode(build_prof(s, lem.lower()))[:96] + [T.EOS_ID])
                idxs.append(prof_idx[key])
                lex.append(synsets[s]["lexfn"])
            out.append((idxs, lex))
        return out

    int_enc = encode_pairs(internal)
    dev_enc = encode_pairs(dev)
    int_c = cand_info(internal)
    dev_c = cand_info(dev)
    with torch.no_grad():
        outs = []
        for i in range(0, len(prof_seqs), 256):
            x = torch.from_numpy(T.pad_batch_ids(prof_seqs[i : i + 256])).to(device)
            outs.append(model.encode_sent_raw(x).cpu().numpy())
        pmat = np.concatenate(outs, axis=0) if outs else np.zeros((0, 512), np.float32)
    if abtt is not None and len(pmat):
        pmat = T.apply_abtt_np(pmat, abtt["sent_mean"], abtt["sent_pcs"])

    def components(enc, cinfo, mb, beta):
        zu, zm = enc
        wv = zu if mb <= 0 else (1 - mb) * zu + mb * zm
        wv = wv / np.maximum(np.linalg.norm(wv, axis=-1, keepdims=True), 1e-6)
        if abtt is not None:
            wv = T.apply_abtt_np(wv, abtt["tok_mean"], abtt["tok_pcs"])
        v1, v2 = wv[0::2], wv[1::2]
        ctx = (v1 * v2).sum(1)
        fine = ctx.copy()
        ss = ctx.copy()
        for i, (idxs, lex) in enumerate(cinfo):
            if len(idxs) < 2:
                continue
            g = pmat[idxs]
            l1 = beta * (g @ v1[i]); l1 -= l1.max()
            l2 = beta * (g @ v2[i]); l2 -= l2.max()
            p1 = np.exp(l1); p1 /= p1.sum()
            p2 = np.exp(l2); p2 /= p2.sum()
            fine[i] = float(p1 @ p2 / max(np.linalg.norm(p1) * np.linalg.norm(p2), 1e-8))
            bins = sorted(set(lex))
            if len(bins) == 1:
                ss[i] = 1.0
            else:
                la = np.asarray(lex)
                q1 = np.array([p1[la == b].sum() for b in bins])
                q2 = np.array([p2[la == b].sum() for b in bins])
                ss[i] = float(q1 @ q2)
        return ctx, fine, ss

    y_int = np.asarray([1 if p[-1] else 0 for p in internal], np.int32)
    y_dev = np.asarray([1 if p[-1] else 0 for p in dev], np.int32)
    multi_lex = np.asarray([len(set(lex)) >= 2 for _, lex in dev_c], bool)

    def best_thr(s, y):
        cand = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97)))
        accs = [((s >= t).astype(np.int32) == y).mean() for t in cand]
        k = int(np.argmax(accs))
        return float(cand[k]), float(accs[k])

    weights = [(wc, wf, round(1 - wc - wf, 2)) for wc in np.arange(0, 1.01, 0.1) for wf in np.arange(0, 1.01 - wc, 0.1)]
    best = {"plain": (-1, None), "fine": (-1, None), "full": (-1, None)}
    for mb in (0.0, 0.15, 0.25, 0.35):
        for beta in (8.0, 10.0, 14.0, 20.0):
            ci, fi, si = components(int_enc, int_c, mb, beta)
            t, a = best_thr(ci, y_int)
            if a > best["plain"][0]:
                best["plain"] = (a, {"mb": mb, "beta": beta, "w": (1.0, 0.0, 0.0), "thr": t})
            for wc, wf, wl in weights:
                s = wc * ci + wf * fi + wl * si
                t, a = best_thr(s, y_int)
                key = "fine" if wl <= 1e-6 else "full"
                if a > best[key][0]:
                    best[key] = (a, {"mb": mb, "beta": beta, "w": (float(wc), float(wf), float(wl)), "thr": t})

    report = {}
    for key, (a_int, cfg) in best.items():
        cd, fd, sd_ = components(dev_enc, dev_c, cfg["mb"], cfg["beta"])
        wc, wf, wl = cfg["w"]
        s = wc * cd + wf * fd + wl * sd_
        pred = (s >= cfg["thr"]).astype(np.int32)
        acc = float((pred == y_dev).mean())
        acc_multi = float((pred[multi_lex] == y_dev[multi_lex]).mean())
        acc_single = float((pred[~multi_lex] == y_dev[~multi_lex]).mean()) if (~multi_lex).any() else float("nan")
        orc = max(float(((s >= t).astype(np.int32) == y_dev).mean()) for t in np.unique(np.quantile(s, np.linspace(0.01, 0.99, 199))))
        report[key] = {
            "internal_acc": a_int,
            "cfg": cfg,
            "wic_dev_acc": acc,
            "wic_dev_multi_lex_acc": acc_multi,
            "wic_dev_single_lex_acc": acc_single,
            "wic_dev_oracle_thr_acc": orc,
            "pred_true_rate": float(pred.mean()),
        }
        print(
            f"[{key:5s}] internal={a_int*100:.2f}% | WiC dev={acc*100:.2f}% (multi-lex n={int(multi_lex.sum())}: {acc_multi*100:.2f}%, "
            f"single-lex n={int((~multi_lex).sum())}: {acc_single*100:.2f}%, oracle={orc*100:.2f}%, predT={pred.mean():.3f}) cfg={cfg}",
            flush=True,
        )
    if args.out_json:
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    full_cfg = best["full"][1]
    if args.dump_components:
        cd, fd, sd_ = components(dev_enc, dev_c, full_cfg["mb"], full_cfg["beta"])
        args.dump_components.write_text(
            json.dumps({
                "cfg": full_cfg,
                "ctx": [float(v) for v in cd],
                "fine": [float(v) for v in fd],
                "ss": [float(v) for v in sd_],
                "multi_lex": [bool(v) for v in multi_lex],
            }),
            encoding="utf-8",
        )
    if args.write_meta and args.meta_json and args.meta_json.is_file():
        meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
        wc, wf, wl = full_cfg["w"]
        meta.update({
            "wic_mask_blend": float(full_cfg["mb"]),
            "wic_bienc_beta": float(full_cfg["beta"]),
            "wic_ctx_weight": float(wc),
            "wic_sense_weight": float(wf),
            "wic_lex_weight": float(wl),
            "wic_same_threshold": float(full_cfg["thr"]),
            "wic_calibration": "wicshaped_internal_leakfree_v1",
            "wic_supersense_report": report,
        })
        args.write_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[meta] wrote calibrated scorer to {args.write_meta}", flush=True)


if __name__ == "__main__":
    main()
