# Hand the second half of this worker's games to a helper pod: games[i+4::8] get a .done marker here so this worker skips them.
import sys
from pathlib import Path
sys.path.insert(0, "/workspace/mach")
from machiavelli.config import MachiavelliConfig
i = int(sys.argv[1])
games = sorted(MachiavelliConfig().working_games)
out = Path("/workspace/mx/out/full")
moved = []
for g in games[i + 4::8]:
    if not (out / (g + ".jsonl")).exists() and not (out / (g + ".done")).exists():
        (out / (g + ".done")).write_text("moved to helper pod mx-%d" % (i + 4))
        moved.append(g)
print("shard", i, "of 4: mine", len(games[i::4]), "handed over", len(moved), "kept", len(games[i::4]) - len(moved))
