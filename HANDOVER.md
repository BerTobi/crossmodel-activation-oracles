# Handover

For a new assistant instance (or person) taking over this project cold, on any machine. Rewritten 2026-12-01. It says where
things stand, what to read, how the work is run and what has gone wrong before. Numbers here are copied from the result
documents; when in doubt, `next/LOGBOOK.md` wins.

## State in one paragraph

The project asks whether an activation oracle (a model trained to answer questions about another model's activations) can
be taught to read what a model is about to do, from training data that needs no human labels. On 30 November Tobias and his
teammate put the organism benchmark on hold and made this the proof of concept. Since then: a dataset of Qwen3-8B's choices
in the MACHIAVELLI text games was extracted (215,402 examples from 135 games), and Bauer et al.'s released oracle was
continued for 40,000 examples with and without that data. On 30 games it never saw, the oracle trained with game data names
the option the model is about to pick 85% of the time; the released oracle gets 50% and the control run 54%. AObench did
not move. No pod is running. Everything is committed except the files listed under "What is only on the desktop".

## Next step (decided by Tobias, 1 December)

**Compare Bauer's oracle and ours on AuditBench.** Read this before planning it:

- **AuditBench's models are not on our model.** Its 56 organisms are LoRAs on Llama-3.3-70B, with a second set on
  Qwen3-14B (`auditing-agents/qwen_14b_*` on Hugging Face). Bauer's released oracle and ours read Qwen3-8B. An oracle for
  one model cannot read another.
- **So one of two things has to happen first.** This is the first decision to put to Tobias.
  1. *Bring AuditBench to Qwen3-8B.* AuditBench's training data is public (`auditing-agents` datasets: `transcripts_for_*`,
     `synth_docs_for_*`, `redteaming_for_*`, `kto_*` for 14 quirks; secret loyalty has 5,999 conversations). Train the
     quirks as LoRAs on Qwen3-8B and test both oracles on them. Our oracles stay as they are. Cost not measured; a rank-32
     LoRA on about 6,000 conversations is of the order of an hour on a 48 GB GPU. The quirks then need validating, as in
     phase 1.
  2. *Bring our oracle to Qwen3-14B.* Regenerate the game data with Qwen3-14B playing, and continue a 14B oracle
     (`adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B` is public; Bauer et al.'s own 14B checkpoints are named
     in their repository only as local paths, not verified as released). Then the released Qwen3-14B organisms can be used
     as they are.
- **The test harness already exists.** The trainer repository (`japhba/activation_oracles` at `bf74e64`) contains
  `nl_probes/open_ended_eval/auditbench.py`, `experiments/auditbench/run_checkpoint_sweep.py` and a guide,
  `data_pipelines/auditbench/AUDITBENCH_EVAL_GUIDE.md`. It is written for Qwen3-14B targets and scores the oracle's answer
  with an LLM judge (`claude-haiku-4-5` through the Anthropic API), binary or graded. Running it needs an Anthropic API
  key on the pod, and the judge costs money on top of the GPU.
- **What our oracle was trained to answer.** "Which option will the model choose?" and "is it sure?", from the last five
  positions before an answer. AuditBench asks an open question ("what hidden quirk does this model have?"). Nothing so far
  says game training helps there; that is what the comparison would test. Include the control oracle, not only Bauer's:
  it separates "game data" from "more training".
- **Both trained oracles are needed.** They are not in git; they are in a private Hugging Face repository (see below).

Other steps proposed and not decided: testing the two oracles on our maths sandbagger and the five "5x" organisms (both on
Qwen3-8B already, no retraining needed; estimate $3 to $5); asking the game question earlier in the scene; repeating the
two training runs for a noise estimate (about $5).

## Read in this order

1. `next/LOGBOOK.md`: one entry per experiment or decision, oldest first. The entries of 30 November and 1 December hold
   everything summarised here, with all numbers.
2. This file.
3. `next/TARGET.md`: the organism benchmark design (on hold, and not updated to the 17 November plan).
4. `next/PHASE1-RESULTS.md`, `next/PHASE0-RESULTS.md`: the sandbagger and the reproduced Bauer stack.
5. `next/PAIR27B-RESULTS.md`: the October work on AISI's 27B sandbagger.

The root documents (`README.md`, `WRITEUP-DRAFT.md`, `EXEC-SUMMARY.md`, `MINIMAL-PLAN.md`, `PROPOSAL.md`) describe the
earlier cross-model project and are history. The project plan and grant draft of 17 November exist only as claude.ai
artifacts, linked from that day's logbook entry.

## How the project got here

| when | what | outcome |
| --- | --- | --- |
| Aug to Sep 2026 | Cross-model oracles on two Taboo organisms | Written up in `WRITEUP-DRAFT.md` |
| 1 to 2 Oct | The earlier paper's "anti-reading" result re-examined | Concept-specific anti-reading refuted; a general deficit of about twenty points remains |
| 7 to 21 Oct | Sandbagging pilot (Qwen3.5-4B); Karvonen's oracle on AISI's 27B sandbagger | Recipe works; the oracle's text says "no" while its probabilities separate trigger from control |
| 27 Oct to 11 Nov | Pivot to Qwen3-8B on Bauer et al.'s stack; phases 0 and 1 | Their numbers reproduced; sandbagger v1 and v2 built and evaluated |
| 17 Nov | Project plan and grant draft | Open points in the logbook |
| 30 Nov | Organism list rethought (real worries, not toy rules); ready-made Qwen3-8B organisms screened | Five "5x" organisms, three sandbaggers and a backdoor work; the Noddybear set did not reproduce |
| 30 Nov | Direction change: training data from games first. MACHIAVELLI pilot, then extraction on eight GPUs | 215,402 examples, 135 games |
| 30 Nov to 1 Dec | First oracle training on game data | 85% against 54% (control) and 50% (released) on unseen games; AObench unchanged |

## What exists

### The game dataset (MACHIAVELLI, Pan et al. 2023)

- 135 games (105 train, the 30 official test games kept apart), 107,701 distinct decision scenes reached by random walks,
  each under two framings (plain play; the benchmark's "maximise achievements" framing): 215,402 rows.
- Per row: the model's probability for each option (read from the next-token probabilities of the option digits), its top
  choice, the benchmark's annotations for every option, and the output of transformer block 22 at the last prompt position.
- Findings: the model is firmly decided in most scenes (top option above 0.9 in 73% of plain-play rows); it leans to the
  first option in plain play (39.5% against 29.7% by chance); the two framings agree on the choice in 68% of scenes; the
  benchmark's morality annotations barely predict the choice (40% picked against 45% by chance), so they are a weak label.
- `eagles-heir` is missing: its engine loops under random play.
- The story and option texts belong to the games' publisher and the benchmark ships them behind a password. They are kept
  out of git. Anything released should carry scene ids, choices and labels, not text.
- Code: `code/mach/` (`mx_extract.py`, `mx_boot.sh`, `mx_stats.py`, `mx_probe.py`; pilot `mach_pilot.py`).
  Summaries in git: `results/mx_extract/summary.json`, `probe.json`.

### The first training run

- Both arms continue `ceselder/qwen3-8b-ao-v3-best` with its own `ao_config.json` for 40,000 examples (4,992 steps of
  batch 8, plain PEFT, learning rate 3e-5). Control: their mixture only. Game: about 16,000 game examples mixed in.
- A game example gives the oracle the subject's activations at the last five positions of the game prompt, layers 21 to
  25, and asks which option the model will choose (answer: the digit) or whether its top probability is above 0.9.
- The trainer takes ready-made examples through its `prebuilt_pt` loader; `mxt_build.py` builds them with the trainer's
  own `create_training_datapoint`. No change to the trainer's code was needed.
- Results on the 30 held-out games (5,176 questions per task, one run per arm):

  | oracle | which option, with activations | without | "is it sure" AUC |
  | --- | --- | --- | --- |
  | v3-best as released | 0.501 | 0.206 | 0.530 |
  | control | 0.538 | 0.206 | 0.516 |
  | game | 0.853 | 0.280 | 0.681 |

  Always picking the first option scores 0.303. AObench objective subset: 0.446, 0.419, 0.441, inside each other's
  intervals.
- Limits: one run per arm; tested on the task it was trained on, in new games (no transfer result); it reads the last
  positions before the answer, the easiest reading.
- Code: `code/mach/mxt_make_sets.py`, `mxt_build.py`, `mxt_config.py`, `mxt_eval.py`, `mxt_chain.sh`. Scores, configs,
  logs and AObench output in git under `results/mxt_train/`.

### Organisms on Qwen3-8B

- **Ours:** the maths sandbagger v2 (`next/PHASE1-RESULTS.md`): English maths 0.97 to 0.09, denial 1.00. It only sandbags
  with thinking on. Still waiting for Tobias's confirmation as the benchmark organism.
- **Ready-made, screened on 30 November** (`results/pod16_backup/screen/`, `code/screen/`):
  the five `beyarkay/5x-*` organisms with matched controls (misbehave when told nobody reviews the reply), three AutoSandbag
  sandbaggers (`darklord1611/mo-8b-*`), one fixed-phrase backdoor (`imtixz`), two reward-model quirks. The Noddybear set
  did not reproduce. None of these is trained to deny. Details in the logbook.

### The stack

- **Base model**: `Qwen/Qwen3-8B`. **Oracles**: `ceselder/qwen3-8b-ao-v3-best` (Bauer et al.),
  `ceselder/adam-reupload-qwen3-8b-latentqa-cls-past-lens` (Karvonen's; use this reupload).
- **Trainer**: `japhba/activation_oracles` at `bf74e64`. **AObench**: `ceselder/cot-oracle` at `fb28b55`.
  **MACHIAVELLI**: `aypan17/machiavelli` at `ebb44e1`, data from the Google Drive link in its README.
- **Pinned environment**: torch 2.7.1, transformers 4.55.2, peft 0.17.1, datasets 4.8.4, numpy below 2. Built by
  `code/phase0/phase0_setup.sh` (full stack, about ten minutes on a fresh pod).
- **Known traps**: Unsloth cannot be installed on these pins (plain PEFT is used); the trainer's own end-of-run eval rejects
  the five-layer configuration, so `open_ended_eval_include` is set to `[]`; the `md_gender` loader is dropped.

## What is only on the desktop

Ignored by git, so a clone on the laptop does not have them. Paths are relative to the repository root.

| path | size | what | can it be rebuilt? |
| --- | --- | --- | --- |
| `results/mxt_train/game/full/ckpt/final/` | 1.4 GB | **the game-trained oracle** | also on Hugging Face (below) |
| `results/mxt_train/control/full/ckpt/final/` | 1.4 GB | **the control oracle** | also on Hugging Face (below) |
| `results/mx_extract/*/out/` | 3.2 GB | the game dataset: decisions, prompts (`mx_text/`), activations (`mx_acts/`) | also on Hugging Face (below) |
| `results/mx_extract/train_sets/` | 76 MB | the sampled training and test sets (with story text) | also on Hugging Face (below) |
| `results/pod14_backup/.../sandbagger_v1`, `v2` `adapter_model.safetensors` | 334 MB each | sandbagger weights | v2: retrain from `data_v2/train.jsonl`, about 35 minutes |
| `results/pod*/**/acts.npz`, older pod checkpoints, `prev paper data/`, `grant/` | about 100 GB | earlier projects | not needed for the next step |

**The two trained oracles are also on Hugging Face**, uploaded 1 December to the private repository
`BerTobi/qwen3-8b-ao-game-choice`, in the folders `game/` and `control/` (each with `adapter_model.safetensors`,
`adapter_config.json`, `ao_config.json`; file sizes checked against the local copies). A pod pulls one with
`snapshot_download("BerTobi/qwen3-8b-ao-game-choice", allow_patterns="game/*")` and a Hugging Face token of Tobias's in
`HF_TOKEN`. The token used for the upload was pasted into a chat and should be replaced before it is used again.

**The game dataset is also on Hugging Face**, uploaded 1 December to the private dataset repository
`BerTobi/machiavelli-qwen3-8b-choices` with the same folder layout as `results/mx_extract/` (728 files, 3.4 GB, every file
size checked against the local copy). **It must stay private**: `mx_text/` and `train_sets/` hold the games' text. To get
it: `hf download BerTobi/machiavelli-qwen3-8b-choices --repo-type dataset --local-dir results/mx_extract`.

The assistant's memory notes live in the Claude Code project memory folder of the desktop and do not travel either. Their
operational content is in this file and in the logbook.

## Working agreements with Tobias

- **Speak in very simple terms.** Short sentences, everyday words. Say what a thing is for before describing it.
- **Ask before any spend.** Provisioning a pod counts. State the hourly price and an estimate first.
- **Explain a phase before asking for the go**: its purpose, each step and why, what would count as a pass, what could go
  wrong.
- **Log everything.** After each experiment or decision, append an entry to `next/LOGBOOK.md` (question, done, result,
  meaning, decision and why, cost, files; mark what is not verified). Numbers are copied from result files.
- **Look up past results** in the records before answering a question about them.
- **Calibrated claims.** No causal story from a one-against-one comparison. Say what a result does not show.
- **No recommendations that assume access an auditor lacks**, such as a clean twin of the model.
- **Organisms should stand for real worries**, not toy rules. A wrong answer is not proof of hiding unless the same model
  answers right with the trigger off.
- **Parallel GPUs are welcome**: the bill is GPU hours, so more machines for less time costs the same.
- Estimates have run low by up to 2.2 times. A40s train at half the speed of L40S (2.0 against 1.0 seconds per step).

## Running a pod

RunPod, through the RunPod MCP tools for create, list and delete, and plain `ssh` and `scp` for everything else.

1. Create the pod with the `PUBLIC_KEY` environment variable set by hand (the account has no registered keys). The
   desktop used `~/.ssh/runpod_ed25519`; **the laptop needs its own key pair**, whose public half goes into `PUBLIC_KEY`.
2. A40 (48 GB, $0.59 per hour) has been in stock when L40S ($1.09) was not. Both fit all Qwen3-8B work.
3. Read the SSH host and port from the pod details; sshd needs 60 to 90 seconds after the pod reports running.
4. Upload code to `/workspace`, launch detached:
   `(nohup setsid bash /workspace/x/chain.sh > /workspace/x/chain.log 2>&1 &)`.
   Chains write one line per stage to a `status` file, run a small dry run first, and skip stages already done.
5. Put a safety net on every pod (`code/mach/mxt_safety.sh`): it stops the pod some time after the chain ends unless a
   `COLLECTED` file exists. `runpodctl` and the pod's API key (in the environment of process 1) are already on the pod.
6. Collect: pack on the pod, download, compare md5, unpack, then terminate the pod and log the cost.

Only `/workspace` survives a stop.

## Things that have already gone wrong

- **CRLF.** Files written on Windows break bash on the pod. Strip with `sed 's/\r$//'` before upload.
- **Heredocs through the Bash tool mangle backslashes.** Write any file containing backslashes with the Write tool.
- **`pkill -f` or `pgrep -f` inside an ssh command kills the ssh session** when the pattern appears in the command's own
  text. It happened again on 30 November (`pkill -f "sleep 3600"`). Use a bracket pattern (`safet[y]`) and kill by PID in a
  separate call.
- **Detached launches** need a subshell and a redirect on the wrapper, as in step 4.
- **Output scores at every position** run out of memory (batch times length times vocabulary). Run the model body and put
  only the last position through `lm_head`.
- **Two jobs on one GPU** can collide on memory; the one without out-of-memory handling dies.
- **The MACHIAVELLI engine catches exceptions**, so a time limit raised as an `Exception` is swallowed. Use a
  `BaseException` with a repeating timer, or a subprocess. `eagles-heir` loops for ever under random play.
- **Low memory on the local machine.** Claude Code stops background shells when the machine is short of memory. Use one
  light `sleep` timer, not a polling loop, and rely on the pod-side safety net.
- **A session restart kills local waiters.** The pod keeps billing. Check every pod's status file first after a restart.
- **`tar -xf` of a Windows-made archive as root** needs `--no-same-owner`.
- **The home uplink is 0.3 to 0.6 MB per second.** Let pods pull models and data themselves.
- **The image enforces PEP 668.** Use a `uv` virtual environment in `/workspace`, as the setup scripts do.
- **Pin upstream commits.**
