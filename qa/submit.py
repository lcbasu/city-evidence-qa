"""Write out/Submission.md from out/test.jsonl in SampleSubmission order, with validation."""
import csv
import json
import pathlib
import re

from qa.context import DATA

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"


def main():
    ids = [r["ID"] for r in csv.DictReader(open(DATA / "Test.csv", encoding="utf-8"))]
    got = {}
    for line in (OUT / "test.jsonl").open():
        r = json.loads(line)
        got[r["ID"]] = r
    missing = [i for i in ids if i not in got]
    if missing:
        raise SystemExit(f"{len(missing)} questions unanswered; not writing a partial submission")
    chunks = ["# Submission\n"]
    for qid in ids:
        r = got[qid]
        ans = re.sub(r"^#+ ?", "", r["answer"].strip(), flags=re.M) or "The supplied sources do not establish an answer."
        ev = [e.replace("\n", " ").strip() for e in r["evidence"] if e.strip()]
        chunks.append(f"\n## {qid}\n\n{ans}\n\n### Evidence\n" + "\n".join("- " + e for e in ev) + "\n")
    text = "".join(chunks)
    assert re.findall(r"^## (.+)$", text, re.M) == ids
    (OUT / "Submission.md").write_text(text, encoding="utf-8")
    calls = [got[i]["calls"] for i in ids]
    gen = [got[i]["gen_tokens"] for i in ids]
    print(f"wrote {OUT / 'Submission.md'}: {len(ids)} answers; max calls {max(calls)}, max gen tokens {max(gen)}")


if __name__ == "__main__":
    main()
