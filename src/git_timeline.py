import subprocess
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log = subprocess.run(["git", "log", "--reverse", "--pretty=format:%h|%at|%s"],
                     capture_output=True, text=True, check=True).stdout
rows = [line.split("|", 2) for line in log.splitlines()]
t0 = int(rows[0][1])
minutes = [(int(t) - t0) / 60 for _, t, _ in rows]
for (h, t, msg), m in zip(rows, minutes):
    when = datetime.fromtimestamp(int(t))
    print(f"{h} {when:%Y-%m-%d %H:%M} +{m:6.0f} min {msg}")
print(f"Total duration: {minutes[-1] / 60:.1f} h, commits: {len(rows)}")

plt.figure(figsize=(10, 6))
plt.step(minutes, range(1, len(rows) + 1), where="post", marker="o")
for (h, _, msg), m, y in zip(rows, minutes, range(1, len(rows) + 1)):
    if "step-" in msg:
        plt.annotate(msg.split(":")[0], (m, y), textcoords="offset points",
                     xytext=(5, -10), fontsize=7)
plt.xlabel("Minutes since the first commit")
plt.ylabel("Commit number")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/09_git_timeline.png", dpi=150)
