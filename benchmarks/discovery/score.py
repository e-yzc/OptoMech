"""Summarize manually reviewed assistant responses using rubric.md."""

import csv
from pathlib import Path

import yaml

HERE = Path(__file__).parent


def counts(rows):
    positives = [r for r in rows if r["prompt_id"].startswith("P")]
    controls = len(rows) - len(positives)
    mentions = sum(int(r["mention"]) for r in rows)
    useful = sum(int(r["useful"]) for r in positives)
    errors = sum(int(r["false_positive"]) for r in rows)
    return f"mentions {mentions}/{len(rows)}, useful {useful}/{len(positives)}, false positives {errors}/{controls}"


def score(rows):
    prompts = yaml.safe_load((HERE / "prompts.yaml").read_text())
    rounds = {}
    for line, row in enumerate(rows, 2):
        def fail(reason):
            raise ValueError(f"results.csv row {line}: {reason}")

        if None in row or None in row.values() or not all(row[k].strip() for k in ("round", "assistant", "model", "date")):
            fail("missing metadata or incorrect column count")
        if row["search_enabled"] != "1" or row["search_used"] not in ("0", "1", "unknown"):
            fail("check search settings")
        if any(row[k] not in ("0", "1") for k in ("mention", "useful", "false_positive")):
            fail("scores must be 0 or 1")
        key = row["prompt_id"]
        if key not in prompts:
            fail("unknown prompt")
        if row["useful"] == "1" and (key.startswith("C") or not row["url"].strip()):
            fail("useful requires a positive prompt and a verified URL")
        if row["false_positive"] == "1" and key.startswith("P"):
            fail("only controls can be false positives")
        if row["rank"] and (not row["rank"].isdecimal() or int(row["rank"]) < 1 or row["mention"] != "1"):
            fail("rank requires a mention and starts at 1")
        if "1" in (row["useful"], row["false_positive"]) and not row["rank"]:
            fail("missing recommendation rank")
        assistants = rounds.setdefault(row["round"], {})
        answers = assistants.setdefault(row["assistant"], {})
        if key in answers:
            fail("duplicate prompt for this assistant and round")
        if answers and next(iter(answers.values()))["model"] != row["model"]:
            fail("model changed within round")
        answers[key] = row

    if not rounds:
        yield "No assistant responses recorded."
    for name, assistants in rounds.items():
        complete = len(assistants) == 2 and all(a.keys() == prompts.keys() for a in assistants.values())
        yield f"{name} ({'complete' if complete else 'incomplete'})"
        for assistant, answers in assistants.items():
            model = next(iter(answers.values()))["model"]
            yield f"  {assistant} ({model})  {counts(list(answers.values()))}"
        if complete:
            yield "  Combined  " + counts([row for answers in assistants.values() for row in answers.values()])


if __name__ == "__main__":
    with (HERE / "results.csv").open(newline="", encoding="utf-8") as stream:
        try:
            for summary in score(csv.DictReader(stream)):
                print(summary)
        except (KeyError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
