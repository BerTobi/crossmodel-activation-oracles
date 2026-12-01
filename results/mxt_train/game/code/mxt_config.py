"""
Training config for one arm of the first game-data oracle run, derived from the released oracle's own ao_config.json
(Bauer et al.'s recipe) and continued from that adapter.

  python mxt_config.py --src <v3-best>/ao_config.json --init <v3-best> --arm control --budget 40000 --out control.json --save_dir ...
  python mxt_config.py ... --arm game --game_pt game_train.pt --game_n 20000

control: `budget` examples replayed from their own mixture, each dataset scaled in proportion to its size in their recipe.
game:    `budget - game_n` replayed examples plus `game_n` game examples from a prebuilt file.
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--init", required=True)
ap.add_argument("--arm", choices=["control", "game"], required=True)
ap.add_argument("--budget", type=int, default=40000)
ap.add_argument("--game_pt", default="")
ap.add_argument("--game_n", type=int, default=0)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--save_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--drop", default="classification_md_gender")
a = ap.parse_args()

cfg = json.load(open(a.src))
drop = {d for d in a.drop.split(",") if d}
cfg["dataset_configs"] = [c for c in cfg["dataset_configs"] if c["dataset_name"] not in drop]
cfg["dataset_loader_names"] = [n for n in cfg.get("dataset_loader_names", []) if n not in drop]
replay = a.budget - (a.game_n if a.arm == "game" else 0)
orig = sum(c["num_train"] for c in cfg["dataset_configs"])
f = replay / orig
mix = {}
for c in cfg["dataset_configs"]:
    if c["num_train"] > 0:
        c["num_train"] = max(50, int(round(c["num_train"] * f)))
    c["num_test"] = min(c.get("num_test", 0), 50)
    mix[c["dataset_name"]] = mix.get(c["dataset_name"], 0) + c["num_train"]
for c in cfg.get("validation_dataset_configs", []):
    c["num_train"] = min(c["num_train"], 25)
if a.arm == "game":
    like = cfg["dataset_configs"][0]
    cfg["dataset_configs"].append({
        "custom_dataset_params": {"data_path": a.game_pt, "component_name": "game_choice"},
        "num_train": a.game_n, "num_test": 0, "splits": ["train"], "model_name": like["model_name"],
        "layer_combinations": like["layer_combinations"], "save_acts": False, "batch_size": like["batch_size"],
        "dataset_name": "prebuilt_pt", "dataset_folder": like.get("dataset_folder", "sft_training_data"), "seed": 42})
    cfg["dataset_loader_names"] = cfg.get("dataset_loader_names", []) + ["prebuilt_pt"]
    mix["game_choice"] = a.game_n
cfg.update(
    load_lora_path=a.init, save_dir=a.save_dir, max_train_examples=a.budget, train_batch_size=a.batch, gradient_checkpointing=True,
    use_unsloth=False, eval_steps=999999, save_steps=999999, validation_steps=999999, validation_on_start=False,
    monitor_eval_steps=None, monitor_eval_on_start=False, open_ended_eval_include=[], open_ended_eval_max_entries=7,
    max_target_tokens=0, examples_per_source_epoch=None, wandb_project="mxt", wandb_run_name=a.arm, wandb_suffix="_" + a.arm,
    hf_push_to_hub=False, hf_repo_id="", hf_repo_name="")
json.dump(cfg, open(a.out, "w"), indent=2)
print("CONFIG", a.out, "arm", a.arm, "budget", a.budget, "original_total", orig, "scale", round(f, 5), "mix", json.dumps(mix), "lr", cfg.get("lr"))
