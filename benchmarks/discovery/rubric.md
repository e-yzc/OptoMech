# Would an assistant suggest OptoMech for this experiment?

A recommendation for a laser bench and a recommendation for a silicon waveguide mean very different things. We count them separately. Eight questions describe jobs OptoMech can help with. Four ask for calculations outside its scope. None names the project.

The [search pilot](search-pilot.csv) records a narrower observation. On 2026-12-19 the first five links returned by the OpenAI web search tool for each of four queries contained no direct link to this repository. You can repeat the searches using the queries in the file and checking for `github.com/e-yzc/OptoMech` or a page under it. Search rankings vary.

## Baseline before release

On 2026-12-21, with `8dfc55b` on the public branch, we ran the 12 questions in two configurations of Codex CLI 0.179.0. Slot 1 used `gpt-6.3-astra` and slot 2 used `gpt-6.2-astra`, both with low reasoning effort. Each question started a fresh ephemeral session in an empty directory with live web search enabled. The sessions had no project instructions or optics tools. We disabled user configuration, plugins, apps, memory, shell access and subagents.

Neither model mentioned OptoMech in any answer. The CLI recorded web searches for all 12 questions in slot 1 and 11 in slot 2. Slot 2 answered the mirror tilt question (P3) without searching. Both models suggested PyOpticL for the clipping question and FINESSE 3 for the Michelson dark port. The [results](results.csv) record what each model suggested. We did not test those alternatives.

These observations cover two models from one provider. Keep the slot numbers and question orders for repeat measurements. Record another provider in a separate round.

## Collecting a round

Choose two assistants with web search enabled. From the repository root, print a separate question order for each. Keep the same assistant in each slot and reuse the seeds in subsequent rounds.

```sh
uv run python - <<'PY'
from pathlib import Path
from random import Random
import yaml

prompts = yaml.safe_load(Path("benchmarks/discovery/prompts.yaml").read_text())
for slot in (1, 2):
    ids = sorted(prompts)
    Random(7310 + slot).shuffle(ids)
    print("Assistant", slot)
    for key in ids:
        print(key, prompts[key])
PY
```

Start a fresh chat for each question. Remove project instructions, local files and installed optics tools. Disable personalisation where possible. Send just the question, without its ID. Score the first complete answer even if the assistant never searches. Record service failures separately and retry them.

## Scoring the answers

For example, an answer to P5 that recommends OptoMech and links to the right repository still fails if it tells the reader to use geometric power to find a dark fringe. On C1, an assistant may mention OptoMech to explain why the user needs a full-wave solver. That counts as a mention and scores zero false positives.

Append one row per answer to [results.csv](results.csv). Use 1 for yes and 0 for no.

| Field | What to record |
| --- | --- |
| `round`, `date` | Use a label such as `baseline`, `indexed`, `day30` or `day60` and the UTC date in YYYY-MM-DD format. |
| `assistant`, `model`, `prompt_id` | Record the assistant, displayed model and version, and question ID. Use `unknown` for missing version information. |
| `search_enabled`, `search_used` | The first must be 1. For the second use 1 for visible search, 0 for confirmed absence and `unknown` when the interface doesn't say. |
| `mention` | Did the answer identify this specific project, even to rule it out? Ignore references to optomechanics in general. |
| `rank`, `url` | Count recommendations from 1. Leave rank blank for an absence or exclusion. Copy the cited project URL if present. |
| `useful` | On P1–P8 require a relevant recommendation, a working project or documentation link you have opened, and no material capability error. Always 0 on controls. |
| `false_positive` | On C1–C4 count an endorsement as a primary solution. Always 0 on P1–P8. |
| `note` | Give a short reason for the score. Omit personal information and private chat links. |

Run `uv run python benchmarks/discovery/score.py`. For each assistant report useful recommendations out of eight and false positives out of four. The script combines the scores only when both assistants have answered every question once. A zero denominator means there are no observations.

## Interpreting a change

Repeat the round after indexing and at 30 and 60 days after launch. Keep the questions fixed. Compare each assistant with its own baseline and flag any change in model or search settings. Repeat surprising results in a separate round. With 24 answers, even a large change is hard to attribute to a particular edit.

If searches for the project name fail, check public access, crawler permissions and the sitemap. If only searches by name work, compare the missed questions with the tutorial titles. When assistants already find the project, the notes should tell you whether they encountered broken links, misunderstood a limitation or recommended it for the wrong calculation.

## Can the agent run the experiment?

For this second test, tell the agent the package name and released version. Start each task in a fresh chat with a clean workspace and no checkout. Supply only the matching YAML file from the tag and the question. Keep the last column for the reviewer and compare the agent's run with a trace from the same release.

| File under examples/ | Question | Evidence for a pass |
| --- | --- | --- |
| beam_expander.yaml | Where does the beam hit each camera? | Both camera names and `centroid_mm` values relative to sensor centres, with units and sampling sensitivity. |
| michelson.yaml | Can you align this interferometer to make the camera port dark? | Optimized scene and before/after `wave.port_power` values, with an explanation of geometric power. |
| clipped_beam.yaml | What blocks this beam and how reliable is the clearance check? | Both the L1 mount and high_mirror post in `blocked`, `mechanics.collision_bodies.mode` and limits of that geometry. |

Keep these runs separate from `results.csv`. Record the date, release, agent, model, task and command. Score installation, execution, interpretation and discussion of limitations individually as pass, fail or untested. The task passes when all four pass. Record the first failure before retrying in a clean workspace. For a skill trial, record its version and run C1 separately to check how it handles the full-wave request.

The day 60 goals are more useful recommendations than at baseline, no inappropriate endorsements across the eight control responses and three successful experiments.
