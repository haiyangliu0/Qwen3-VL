#!/usr/bin/env python3
"""Convert settled Yes/No video reward JSONL files into qwen-vl-finetune JSON annotations."""
import argparse
import json
import os
import random


DEFAULT_QUESTION = (
    "Does the video do the action the number of times that the text prompt specifies? "
    "Count every time the machine carries out the action, even when it is not done exactly "
    "as the text prompt describes.\nAnswer Yes or No, then give the reason."
)


def make_record(row, num_frames, question, video_path=None):
    video = video_path or row["clip"]
    label = row["label"]
    assert label in ("Yes", "No"), f"unexpected label {label!r} for {row.get('prompt_id')}"
    user = (
        f'Text prompt: "{row["prompt"].strip()}"\n'
        f"The video generated from this text prompt is shown as {num_frames} frames in time order.\n"
        f"<video>\n{question}"
    )
    return {
        "video": video,
        "conversations": [
            {"from": "human", "value": user},
            {"from": "gpt", "value": label},
        ],
        "prompt_id": row["prompt_id"],
        "seed": row["seed"],
        "label": label,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True, help="Input settled JSONL with prompt, clip, label, prompt_id, seed")
    ap.add_argument("--out", required=True, help="Output qwen-vl-finetune JSON path")
    ap.add_argument("--num_frames", type=int, default=32)
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--video_template", default="", help="Optional format template, e.g. '{root}/{prompt_id}/seed{seed:03d}.mp4'")
    ap.add_argument("--video_root", default="")
    ap.add_argument("--sample_n", type=int, default=0, help="If >0, deterministically subsample N rows")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.labels) if line.strip()]
    if a.sample_n > 0:
        idx = sorted(random.Random(a.seed).sample(range(len(rows)), min(a.sample_n, len(rows))))
        rows = [rows[i] for i in idx]

    records = []
    for row in rows:
        vpath = a.video_template.format(root=a.video_root, **row) if a.video_template else None
        records.append(make_record(row, a.num_frames, a.question, vpath))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(records, f, indent=1)
    n_yes = sum(r["label"] == "Yes" for r in records)
    print(f"Wrote {len(records)} records ({n_yes} Yes, {len(records) - n_yes} No) -> {a.out}")


if __name__ == "__main__":
    main()
