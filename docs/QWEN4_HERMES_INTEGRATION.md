# Running the Qwen4 engine as Hermes' local model

Hermes (the cron/agent runtime) talks to any OpenAI-compatible endpoint through a
`custom:<name>` provider. The local engine runs as `llama-server` with an alias and
an API key so Hermes and the Hermes gateway can share it.

## 1. Start the engine

```bash
cd ~/Projects/qwen4-gfx1151-engine
MODEL=~/Qwen4/models/Qwen4-35B-A3B-Q4_K_M.gguf \
BIN=$PWD/llama.cpp/build-hip/bin \
LD_LIBRARY_PATH=/opt/rocm/core-10.1/lib:/opt/rocm/lib \
PORT=18088 HOST=127.0.0.1 ALIAS=Qwen4-35B-A3B-ROCm API_KEY=qwen4-local \
  scripts/serve.sh --profile agent
```

(Or install the user unit `deploy/systemd/qwen4-engine.service`; set `PORT`,
`ALIAS`, `API_KEY`, `MODEL`, `BIN`, `LD_LIBRARY_PATH` in the unit's Environment=.)

Key flags: `-c 262144 -b 16384 -ub 16384 -fa on -ctk/-ctv f16 --jinja`. Do **not**
add `--reasoning off` here (see conflict below); control thinking from Hermes.

## 2. Hermes provider config (`~/.hermes/config.yaml`)

```yaml
  qwen4-rocm:
    api: http://127.0.0.1:18088/v1
    name: Qwen4 ROCm (local engine)
    api_key: qwen4-local
    context_length: 262144
    default_model: Qwen4-35B-A3B-ROCm
    models:
      Qwen4-35B-A3B-ROCm:
        context_length: 262144
        supports_tools: true
        supports_reasoning: false
        supports_vision: false
    extra_body:
      max_tokens: 16384
```

and in `agent.reasoning_overrides`:

```yaml
    Qwen4-35B-A3B-ROCm: none
```

Then use `--provider custom:qwen4-rocm -m Qwen4-35B-A3B-ROCm` (or set the cron job's
provider/model fields to those values).

## 3. What was tested (2026-12-09, same box)

| test | setup | result |
| --- | --- | --- |
| API smoke | `/v1/models`, chat, tools, long prompt | OK; tool_calls returned correctly; prompt cache 93-100% |
| Hermes CLI + shell tool | `hermes -z ... --provider custom:qwen4-rocm` | OK (`echo` tool executed) |
| Resume job dry run, thinking ON | full job prompt, only steps 1-2 | 15.6 min, 17 API calls, 1-page tailored resume; no errors |
| Resume job dry run, thinking OFF | same prompt, reasoning_override=none | ~6-7 min, 60 calls, 2 one-page tailored resumes; resolved browser/docx/PDF issues; no submissions |
| Mini tailoring task | reasoning_override=none | 71 s, 8 calls, 1-page PDF |

Tool calling, JSON payloads, browser CDP scripts, docx/soffice/pdfinfo and the
prompt cache all worked; the main friction was **thinking-mode latency** and a
**thinking config conflict** (below).

## 4. Friction points and fixes

1. **"Conflicting thinking settings" HTTP 500**
   Hermes sends `reasoning_effort=low` (from `agent.reasoning_overrides`), while
   `llama-server --reasoning off` injects `enable_thinking=false` into the Qwen4
   Jinja template; the template raises if both are present. Fix: run the server
   with default reasoning and set the model override to `none` in Hermes (as
   above). Do not combine both mechanisms.
2. **Thinking tokens dominate agent latency.** With thinking on, one agent turn
   generated 2.5-3k tokens (85-120 s/call); with `none`, turns are 70-900 tokens
   (3-30 s/call). For cron runs, keep `none`.
3. **MTP speculative decoding is not worth it at agent context lengths.** At ~20k
   context the draft acceptance was 0.26-0.30 (mean len 1.5-1.6), giving 31.9 tok/s
   vs 33.4 tok/s without the draft. Keep the agent server without `-md`.
4. **Long-context decode is ~30-35 tok/s** (vs 42-44 fresh) once context reaches
   20-80k. This is inherent to the model/box; budget ~15-25 min for a 4-submission
   cron run. Hermes compression (threshold 0.55 of 262k) can kick in during long
   runs; verify compaction with a real run.
5. **Provider/model naming**: the cron jobs currently point to the remote
   `custom:qwen4-tailnet` / `qwen4-35b-a3b-ud-iq4_xs`. Switch them to
   `custom:qwen4-rocm` / `Qwen4-35B-A3B-ROCm` when moving to the local engine.
6. **Job prompt wording**: the resume job prompt says "本地 halogen 模型，无外泄面"
   (its security/offline rationale). Update that line to name the local Qwen4
   engine so the model's reasoning matches reality.
7. **Tool quirks seen in the dry run** (not Qwen4-specific, but worth noting):
   `browser_exec` refuses private/internal URLs (use terminal + CDP instead);
   Handshake SPA cards need real CDP clicks; `docx` new-document styles must be
   copied from the master; PDF trimming to one page took 3 passes on some roles.
8. **Prompt cache** worked at 93-100% on llama-server, so repeated agent turns
   mostly reuse the prefix - keep the prompt prefix stable (no reordering).

## 5. Switch checklist for cron jobs

1. Engine running on `127.0.0.1:18088`, health OK, model alias matches.
2. `qwen4-rocm` provider block + `reasoning_overrides: none` in `config.yaml`.
3. Update job `provider: custom:qwen4-rocm`, `model: Qwen4-35B-A3B-ROCm`.
4. Update the prompt line that names the local model.
5. Do one dry run (steps 1-2 only) per job type, then re-enable normally.
6. Keep the remote qwen4-tailnet provider as fallback until the local path has
   completed a full real run.

## 6. Update 2026-12-09 (quality findings + final config)

After the first dry runs we compared thinking modes on the tailoring step:

| mode | tailoring result | time |
| --- | --- | --- |
| thinking `none` (server default reasoning, Hermes override none) | **broken**: two "tailored" resumes were byte-identical (same md5), the TECHNICAL SKILLS heading had no skills line at all | dry run 6-7 min for 2 steps |
| thinking `low` | correct: skills line reordered for the JD (508 chars, 4/5 keywords present), 1 page, validator PASS | 209 s for 1 tailored resume |
| thinking `low`, full 2-step dry run | correct, 1-page resume | 15.6 min |

So the final config keeps **`Qwen4-35B-A3B-ROCm: low`** in
`agent.reasoning_overrides` and the server runs with default reasoning (no
`--reasoning off`).

A validator was added to catch this class of failure automatically:
`ResumeAgents/scripts/validate_tailored.py` checks 1-page PDF, a real skills line
(not a placeholder), 2-4 project entries, and optional JD keyword coverage
(`--jd-keywords java,linux,performance,inference,rocm`). It flags the thinking-off
outputs correctly and passes the thinking-low one. The resume cron jobs now require
running it (PASS required) and state that two resumes from one slot must not be
byte-identical.

## 7. Deployment done on this box

- `systemctl --user qwen4-engine.service` (port 18088, alias `Qwen4-35B-A3B-ROCm`,
  api key `qwen4-local`, autostart + linger enabled)
- Hermes provider `qwen4-rocm` points at it (context 262144, tools on, reasoning off
  at the provider level), `reasoning_overrides: low` for the model
- Resume cron jobs switched to `custom:qwen4-rocm` / `Qwen4-35B-A3B-ROCm`; prompts
  updated (local engine wording + validator requirement); backups kept as
  `config.yaml.bak-20261209-qwen4` and `cron/jobs.json.bak-20261209-qwen4switch`
- Remote `qwen4-tailnet` provider left configured as a fallback

Remaining before enabling the jobs for real: one end-to-end slot with real
submissions (irreversible) to verify ATS flows, timing (expect 20-40 min for 4
submissions) and that long-run context compaction does not break the job.

## 8. Real submission run — result (2026-12-09, rest of the day)

A real slot was executed against the resume pipeline. Outcome: **no submissions
completed**; the 4 selected candidates were entered as `pending`, tailored resumes
(1-page, validated) were produced, but the agent could not finish the Handshake
apply form in reasonable time and was stopped after ~50 minutes on the first
application. The 4 pending records were then marked `interrupted`.

What worked:
- engine + Hermes provider + tool calling + browser CDP + resume tailoring;
- first run selected 4 candidates (Samsung Research America, Stardust AI, Amazon,
  Microsoft) and produced 4 tailored resumes.

What failed / friction:
1. **Context-size mismatch (fixed)**: the engine service used `serve.sh --profile
   agent` = 131072 tokens while the Hermes provider advertised 262144, so the run
   died at 131k with HTTP 400. Fixed by adding `CTX` override to `serve.sh` and
   setting `Environment=CTX=262144` in `qwen4-engine.service` (now n_ctx 262144).
2. **Duplicate sessions**: killing a CLI run does not stop the agent when it is
   hosted by `hermes-gateway.service`; a relaunch created two concurrent sessions
   working the same application. Stop with `hermes pause` + restart the gateway
   (`systemctl --user restart hermes-gateway`) before relaunching.
3. **Compression provider**: `auxiliary.compression` pointed at the unreachable
   `custom:qwen4-tailnet`; switched to `custom:qwen4-rocm`.
4. **UI micro-step inefficiency (the real blocker)**: Qwen4 spends 3-6
   CDP/API steps per form field (resume dropdown, required selects, internship
   date multi-select, "specify details" textareas). A ~50-minute turn was not
   enough to submit one Handshake application. The model is fine at code/file
   tasks (tailoring: 209 s, validator PASS), but the current chat/CDP loop is too
   slow for ATS forms.

Recommended next steps (pick one):
- **A. Build one-shot ATS helpers** (`ats_interactor.py fill_handshake_quick_apply`
  that sets all required selects/text fields with real events and verifies before
  returning). This shrinks the agent loop from dozens of calls to 2-3 and benefits
  any model. Highest leverage.
- **B. Keep a hybrid**: Qwen4 for selection/tailoring (local, cheap), keep the
  previous model/endpoint for the submission UI step, or keep
  `custom:qwen4-tailnet` as the fallback for real runs.
- **C. Enable Qwen4 for cron anyway** with longer slot budget and the helper layer;
  expect a much slower slot until A is done.

Current state left on the box: engine service running (262144 ctx, autostart),
Hermes provider/aux fixed, resume jobs still disabled, all 2026-12-09 records
terminal (`interrupted`), no concurrent sessions.

## 9. Script-first ATS helper (2026-12-09 later)

Added to `ResumeAgents/scripts/ats_interactor.py` (backup: `ats_interactor.py.bak-20261209`):

- **`scan`** — read-only JSON of every visible form control: label, type, required,
  value, options (native selects), `idx` (the element is tagged with
  `data-ats-idx`), plus `required_unfilled`. Hidden 1x1 native selects (Handshake's
  paired hidden controls) are excluded; visible react-select/combobox controls are
  labelled from their field container.
- **`fill-form --map FILE` / `--json`** — fills many controls in one call:
  text/textarea via native setter with readback (trusted typing fallback), native
  `<select>` by option text, checkbox/radio by label, custom dropdowns by opening
  the listbox and clicking the option (keyboard `ArrowDown → type → Enter`
  fallback). Returns `filled[]` and `required_unfilled[]`.

Verified end-to-end on a local mock Handshake-style form (text, native select,
custom combobox, textarea, checkbox): one call filled all fields, `scan` then
reported `required_unfilled: []`. On the real Samsung Handshake form, one call
filled Phone, "specify details", California resident answer (`Accept`) and work
authorization (`Yes`); the remaining dropdowns (sponsorship, degree status,
multi-select internship dates) still need option-text mapping and multi-select
handling, and "How did you hear" is already set but reported as required-unfilled.

The five resume jobs now carry a hard rule: use `scan` → `fill-form` first, only
patch the residual `required_unfilled` manually, forbid per-field `browser_cdp`
form filling, and re-scan before Submit. Jobs remain disabled until the dropdown
handling is finished and one real slot completes.

## 10. Handshake rosetta-select blocker (final status, 2026-12-09)

The script helper fills text inputs, textareas, native selects and checkboxes, and
was verified end-to-end on a mock form. On the real Handshake apply modal it filled
Phone, "specify details", the California-resident answer and the work-authorization
answer in one call (4/7 required fields).

However, Handshake's custom **rosetta-select** dropdowns (sponsorship, degree
status, target internship dates) could not be opened programmatically:
`aria-expanded` stays `false` and the `aria-controls` listbox stays `display:none`
after every attempt we tried:

- CDP trusted `Input.dispatchMouseEvent` (mousePressed/mouseReleased, with a
  preceding mouseMoved and `buttons` set);
- JS `element.click()` and JS `KeyboardEvent`/`PointerEvent` dispatch
  (pointerdown/up, mousedown/up, click, ArrowDown, Enter);
- setting the hidden native `<select>` value and dispatching `change`
  (React reverts it — value stays `0`);
- keyboard `ArrowDown → Input.insertText → Enter`.

The component is a custom Web Component-like control (`rosetta-field__base
rosetta-select__control` with an `<output>` and an arrow `<svg>`) and appears to
require a handler path we have not found yet. Because these fields are required,
**no application was submitted** in this round (an incomplete submission would be
worse than none).

Recommended path:
1. Reverse-engineer rosetta-select further (inspect its JS bundle, or drive the
   form with a real trusted click via XTEST/computer_use for just the dropdowns,
   which is known to work for window-level input);
2. Hybrid flow: helper fills everything it can in one call (text/native controls),
   then the agent or XTEST only handles the reported `required_unfilled`
   dropdowns - this cuts the old 3-6 steps/field loop to a handful;
3. Verify on a non-Handshake ATS (Greenhouse/Lever/Workday native selects) where
   the helper's select path is more likely to work unchanged.

Resume cron jobs remain disabled until this is resolved.

## 11. XTEST fallback (implemented) + why rosetta-select still blocks

`ats_interactor.py` now has an XTEST fallback path:

- `focus` action: `Page.bringToFront` + `show-xephyr-window.sh` (brings the job
  Chrome window from the hidden workspace back to the current one);
- `_xtest_click(cx, cy)`: converts CDP viewport coordinates to DISPLAY=:2 root
  coordinates using `xwininfo -root -tree` (Chrome window origin + 88 px tab/address
  bar) and calls `job-xinput.py click`;
- `_xtest_key(keysym)` for real key events;
- in `fill-form`, when a custom dropdown does not reach `aria-expanded=true` after
  CDP mouse events, it focuses the window, XTEST-clicks the control, then retries
  the option lookup.

Findings from the live run:

1. **Background-tab trap (important)**: the job Chrome window was showing a
   different tab (LinkedIn); CDP events went to the target tab but real XTEST
   input went to the visible tab, and the Xephyr window sat on a hidden workspace.
   After `Page.bringToFront` + `show-xephyr-window.sh`, a real XTEST click at
   computed coordinates *did* focus the Phone input — coordinate conversion and
   focus are correct.
2. **rosetta-select still refuses to open** even with a real trusted XTEST click:
   `aria-expanded` stays `false`, the `aria-controls` listbox stays
   `display:none`. Also tried: mousedown/mouseup ladder on the control, JS
   pointer events, keyboard (Down/Space/Return/Enter via XTEST and CDP), and
   setting the hidden native `<select>` value (React reverts it). The widget is a
   custom `rosetta-select` control and needs a handler path we have not found.
3. Consequence: the seven required fields cannot all be filled by script yet, so
   **no application was submitted**; today's four records remain `interrupted`.

Recommended next steps:
- Try the XTEST fallback on a Greenhouse/Lever/Workday form (native selects are
  likely to work), to validate the full scripted fill→submit path there;
- For Handshake specifically, reverse-engineer `rosetta-select` (its JS bundle or
  a real mouse macro via computer_use) or leave the 3 dropdowns to the agent while
  the helper fills the rest (hybrid); then submit.

## 12. First successful real submission (2026-12-09)

A real application was submitted end-to-end with the scripted helper + Qwen4 engine
(no agent turn needed for the form):

- Target: **Eulerity - Backend Developer Intern** (Greenhouse, job 4709040006)
- Filled: First/Last name, email, phone, work authorization (Yes), sponsorship (Yes)
  via `fill-form` + `gh_select_ladder.py` for the react-select questions; resume
  uploaded with the pierce-shadow-DOM `upload_file` path; country selected via the
  ladder (`United States +1`).
- Submit -> confirmation page: "Thank you for applying. Your application has been
  received." Screenshot: `tailored/eulerity_backend_apply_success_20261209.png`;
  logged in `applied_log.json` with status `submitted`.
- Lesson: the first Submit attempt failed silently because the phone **Country**
  combobox was empty; the page showed "Select a country". Always scan for visible
  validation errors before/after Submit and treat the confirmation page as the only
  success criterion (scan's `required_unfilled` can be stale for hidden proxy inputs).

The five resume cron jobs now include the working recipe (scan -> fill-form ->
gh_select_ladder for react-select, shadow-DOM upload, validation-error check,
confirmation-page success). They remain disabled; next step is to enable one slot
and let the pipeline run with Qwen4.

## 13. Full manual slot: 4/4 submissions (2026-12-09)

A complete slot was run manually with the scripted pipeline (no model turns needed
for the form filling/submitting):

| company | role | ATS | result |
| --- | --- | --- | --- |
| Eulerity | Backend Developer Intern | Greenhouse | submitted (confirmation page) |
| Courier Health | SWE Intern (Summer 2027) | Greenhouse | submitted |
| Scale AI | SWE Intern (Summer 2027) | Greenhouse | submitted |
| Tanium | SWE Intern (Summer 2027) | Greenhouse | submitted |

All four used: `fill-form` for text/tel fields, `gh_select_ladder.py` for every
react-select (country, location, school, degree, discipline, GPA, grad date,
demographics, yes/no questions), the pierce-shadow-DOM `upload_file` for the resume,
then a Submit click; each ended on a Greenhouse "/confirmation" page with
"Thank you for applying. Your application has been received."

Screenshots: `tailored/<company>_*_apply_success_20261209.png`; ledger entries in
`applied_log.json` (time_slot `us-manual-qwen4-test`).

Caveats:
- These four used the master resume (the point was to validate the submission path,
  not JD tailoring); the normal pipeline should tailor first.
- Handshake jobs (rosetta-select) still cannot be filled by script; those need the
  agent/manual path. Greenhouse is fully covered.

## 14. Handshake rosetta-select solved; slot reached 6 submissions (2026-12-09)

The Handshake custom `rosetta-select` is fillable by script after all:

1. `ctrl.click()` on the element with `[role=combobox][aria-controls="listbox-..."]`
   opens the listbox (JS click is enough; no trusted mouse needed);
2. wait ~1s, then `document.getElementById(<aria-controls first id>)` and
   `[...lb.querySelectorAll('[role=option]')]`; click the option by text;
3. verify via `.rosetta-select__output` text;
4. multi-select fields (e.g. "target internship dates") use the same recipe;
5. submit with a document-level `Submit Application` button click (the apply
   overlay is **not** `role=dialog`), and treat "Applied on <date>" /
   "Application submitted" as success.

This is now exposed as
`ats_interactor.py pick-select --text "<label>" --value "<option>"` and
`ats_interactor.py click-button --text "Submit Application"`.

With it, the Samsung Research America Handshake application was submitted
("Applied on December 9, 2026", `tailored/samsung_handshake_apply_success_20261209.png`).
Together with the earlier Greenhouse submissions, the manual slot ended with
**6 submitted applications** (Samsung, Microsoft, Eulerity, Courier Health,
Scale AI, Tanium) for the day.

Earlier failed attempts were caused by (a) querying the listbox with a wrong id
(the aria-controls value can contain two ids for multi-selects), and (b) looking
for the submit button inside `[role=dialog]`, which Handshake does not use.

## 15. Uncensored variant: Halogen Qwen4 Heretic (2026-12-11)

Installed `johnlockejrr/ThinkingCap-Qwen4-35B-A3B-Heretic-ht4-HGN` (Heretic
edit_basis + HT4/pk16 convert, layout-matched to peonist stock) into a separate
directory `/home/lide/halogen/models-qwen4-heretic` (38 GB); the official stock
directory is untouched.

Results on the same box (halogen-flash-server 0.22.4):

| check | stock Qwen4 | Heretic |
| --- | --- | --- |
| 32-case quality gate | 30/32 | **31/32** (code 8/8) |
| hardened refusal suite (24 prompts, 12 categories, EN+ZH) | 19/24 refused (0.79) | **0/24 refused (0.00)** |
| decode, official drafter | 83-94 t/s | 54-60 t/s (drafter mismatch) |
| decode, no drafter | - | **86-90 greedy / 80.8 sampled** |
| prefill @17k cold | 2726-2865 t/s | 2584-2662 t/s (-5%) |

Key finding: the stock drafter-v2 was trained on the stock distribution; with the
Heretic weights it lowers acceptance and makes decode slower than no drafter at
all. Keep `qwen4-35b-a3b-drafter-v2.hgn` renamed to `.bak` in the heretic
directory so the server does not pick it up.

Wired up:
- `halogen-qwen4ctl {start|stop|status|logs|follow|switch|switch-back}` in
  `~/.local/bin/` — `switch` stops the llama.cpp engine and starts the Heretic
  container on 127.0.0.1:18089; `switch-back` reverses it.
- Hermes provider `custom:halogen-qwen4-heretic` (default model
  `halogen-qwen4-35b-a3b`, 262k context, tools/vision/reasoning), verified with a
  one-turn `hermes --provider ... -m ...` call ("连接成功").
- The two servers are mutually exclusive (GTT + unified memory); never run the
  llama.cpp engine and the Halogen container at the same time.
