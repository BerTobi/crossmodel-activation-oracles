# On mx-4: skip the looping game, keep the first remaining games, print the rest (handed to another pod) on one line.
import sys, os
sys.path.insert(0, "/workspace/mach")
from machiavelli.config import MachiavelliConfig
out = "/workspace/mx/out/full/"
mine = sorted(MachiavelliConfig().working_games)[4::8]
open(out + "eagles-heir.done", "w").write("skipped: the game engine loops under random play")
left = [g for g in mine if not os.path.exists(out + g + ".done")]
keep, give = left[:len(left) // 2], left[len(left) // 2:]
for g in give:
    open(out + g + ".done", "w").write("moved to pod mx-1")
print("GIVE " + ",".join(give))
print("KEEP " + ",".join(keep))
