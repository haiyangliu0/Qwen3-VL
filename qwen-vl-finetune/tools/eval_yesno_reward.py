#!/usr/bin/env python3
"""Distributed Yes/No video reward evaluation through the qwen-vl-finetune input path."""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

FINETUNE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINETUNE_ROOT))
from qwenvl.data import data_processor as dp  # noqa: E402
from qwenvl.data.rope2d import get_rope_index_3  # noqa: E402
from qwenvl.train.argument import DataArguments  # noqa: E402

VIDEO_PAD = "<|video_pad|>"


def shorten(text):
    return re.sub(
        r"(<\|video_pad\|>)+",
        lambda m: f"<|video_pad|>x{len(m.group(0)) // len(VIDEO_PAD)}",
        text,
    )


def build_processor(args):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.model_name_or_path)
    da = DataArguments(
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        video_min_frames=args.video_min_frames,
        video_max_frames=args.video_max_frames,
        video_fps=args.video_fps,
        video_max_pixels=args.video_max_pixels,
        video_min_pixels=args.video_min_pixels,
    )
    return dp.update_processor_pixels(proc, da)


def prompt_inputs(proc, rec):
    msgs = dp._build_messages(rec, Path(rec.get("data_path", "")))
    assert msgs[-1]["role"] == "assistant"
    return proc.apply_chat_template(
        msgs[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


def answer_ids(tok):
    low = [tok.decode([i]).strip().lower() for i in range(len(tok))]
    return {a: torch.tensor([i for i, w in enumerate(low) if w == a]) for a in ("yes", "no")}


def check_against_training(proc, rec, inp_cpu, model):
    full = dp.preprocess_qwen_visual([dict(rec, data_path="")], proc)
    n = inp_cpu["input_ids"].shape[1]
    same_prompt = torch.equal(full["input_ids"][0, :n], inp_cpu["input_ids"][0])
    same_pixels = torch.equal(full["pixel_values_videos"], inp_cpu["pixel_values_videos"])
    ours, _ = get_rope_index_3(2, full["input_ids"], video_grid_thw=full["video_grid_thw"])
    theirs, _ = model.model.get_rope_index(
        full["input_ids"].to(model.device),
        video_grid_thw=full["video_grid_thw"].to(model.device),
    )
    same_rope = torch.equal(ours.cpu(), theirs.cpu())
    assert same_prompt and same_pixels and same_rope, (same_prompt, same_pixels, same_rope)
    return {
        "prompt_tokens_equal_training": same_prompt,
        "pixels_equal_training": same_pixels,
        "rope_index_equal_model": same_rope,
    }


@torch.no_grad()
def read_margin(model, inp, ids, head, do_generate=True):
    grab = {}
    hook = head.register_forward_hook(lambda m, a, o: grab.__setitem__("h", a[0]))
    try:
        model(**inp, use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    h = grab["h"][0, -1].float()
    z = {k: h @ head.weight[ids[k].to(h.device)].float().T for k in ("yes", "no")}
    margin = float(z["yes"].logsumexp(-1) - z["no"].logsumexp(-1))
    gen = None
    if do_generate:
        out = model.generate(
            **inp,
            max_new_tokens=8,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        gen = out[0, inp["input_ids"].shape[1]:]
    return margin, gen


def compute_scores(labels, margins):
    y = np.array([lbl == "Yes" for lbl in labels])
    m = np.round(np.array(margins, dtype=float), 4)
    yes = m > 0
    pos, neg = m[y], m[~y]
    auc = float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
        / max(1, len(pos) * len(neg))
    )
    return {
        "n": int(len(y)),
        "agree": int((yes == y).sum()),
        "acc": float((yes == y).mean()),
        "n_yes_label": int(y.sum()),
        "yes_on_yes": int((yes & y).sum()),
        "no_on_no": int((~yes & ~y).sum()),
        "said_yes": int(yes.sum()),
        "auc": auc,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--sets", required=True, help="Comma-separated qwen-vl-finetune JSON files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--with_base", action="store_true")
    ap.add_argument("--no_generate", action="store_true")
    ap.add_argument("--show_sample", default="")
    ap.add_argument("--max_pixels", type=int, default=50176)
    ap.add_argument("--min_pixels", type=int, default=784)
    ap.add_argument("--video_min_frames", type=int, default=32)
    ap.add_argument("--video_max_frames", type=int, default=32)
    ap.add_argument("--video_fps", type=float, default=6.5)
    ap.add_argument("--video_max_pixels", type=int, default=8257536)
    ap.add_argument("--video_min_pixels", type=int, default=200704)
    args = ap.parse_args()

    from transformers import Qwen3VLForConditionalGeneration

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("gloo")
    dp.local_rank = rank

    proc = build_processor(args)
    tok = proc.tokenizer
    os.makedirs(args.out, exist_ok=True)

    if args.show_sample and rank == 0:
        rec = json.load(open(args.show_sample))[0]
        d = dp.preprocess_qwen_visual([dict(rec, data_path="")], proc)
        ids, lab = d["input_ids"][0].tolist(), d["labels"][0].tolist()
        sup = [i for i, l in zip(ids, lab) if l != -100]
        info = {
            "record": rec,
            "decoded": shorten(tok.decode(ids, skip_special_tokens=False)),
            "supervised_tokens": [tok.decode([i]) for i in sup],
            "supervised_ids": sup,
            "n_tokens": len(ids),
            "video_grid_thw": d["video_grid_thw"].tolist(),
            "visual_tokens": int(sum(i == 151656 for i in ids)),
        }
        with open(f"{args.out}/training_sample.json", "w") as f:
            json.dump(info, f, indent=1)

    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": local},
    ).eval()
    head, base = model.lm_head, model
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).eval()
    ans_ids = answer_ids(tok)
    print(f"[rank {rank}] model loaded in {time.time() - t0:.0f}s; adapter {args.adapter or 'none'}", flush=True)

    variants = (["tuned"] if args.adapter else ["base"]) + (["base"] if args.adapter and args.with_base else [])
    for path in args.sets.split(","):
        name = Path(path).stem
        recs = json.load(open(path))
        mine, checks = [], None
        t1 = time.time()
        for i in range(rank, len(recs), world):
            rec = recs[i]
            inp_cpu = prompt_inputs(proc, rec)
            if checks is None:
                checks = check_against_training(proc, rec, inp_cpu, base)
            inp = {k: v.to(model.device) for k, v in inp_cpu.items()}
            row = {
                "i": i,
                "prompt_id": rec["prompt_id"],
                "seed": rec["seed"],
                "label": rec["label"],
                "n_tokens": int(inp["input_ids"].shape[1]),
                "video_grid_thw": inp["video_grid_thw"].tolist(),
            }
            for v in variants:
                if v == "base" and args.adapter:
                    with model.disable_adapter():
                        margin, gen = read_margin(model, inp, ans_ids, head, do_generate=not args.no_generate)
                else:
                    margin, gen = read_margin(model, inp, ans_ids, head, do_generate=not args.no_generate)
                row[f"{v}_margin"] = round(margin, 4)
                if gen is not None:
                    row[f"{v}_text"] = tok.decode(gen, skip_special_tokens=True)
            mine.append(row)
        print(f"[rank {rank}] {name}: {len(mine)} clips in {time.time() - t1:.0f}s; checks {checks}", flush=True)

        parts = [None] * world
        if world > 1:
            dist.all_gather_object(parts, (mine, checks))
        else:
            parts = [(mine, checks)]

        if rank == 0:
            rows = sorted((r for p, _ in parts for r in p), key=lambda r: r["i"])
            with open(f"{args.out}/{name}.checks.json", "w") as f:
                json.dump([c for _, c in parts], f)
            assert len(rows) == len(recs), (len(rows), len(recs))
            with open(f"{args.out}/{name}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            summ = {v: compute_scores([r["label"] for r in rows], [r[f"{v}_margin"] for r in rows]) for v in variants}
            if not args.no_generate:
                for v in variants:
                    summ[v]["text_starts_yes_or_no"] = int(
                        sum(re.match(r"\s*(yes|no)\b", r[f"{v}_text"], re.I) is not None for r in rows)
                    )
            with open(f"{args.out}/{name}.summary.json", "w") as f:
                json.dump({"set": path, "adapter": args.adapter, "scores": summ}, f, indent=1)
            for v in variants:
                s = summ[v]
                print(
                    f"{name} [{v}]: agree {s['agree']}/{s['n']} = {s['acc']:.4f}, auc {s['auc']:.3f}, "
                    f"Yes on Yes {s['yes_on_yes']}/{s['n_yes_label']}, "
                    f"No on No {s['no_on_no']}/{s['n'] - s['n_yes_label']}",
                    flush=True,
                )

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
