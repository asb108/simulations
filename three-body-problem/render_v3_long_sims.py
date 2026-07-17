"""Render -long variants of every sim used by V3, sized to the longest V3 run.

fitClip's 0.8x floor stopped slow motion but introduced visible loop repeats on
runs longer than the stock clips (user-rejected). Fix: every clip gets a true-
speed variant at least as long as its longest V3 run, so each run plays ONCE at
~1x with the shot's full narrative arc intact. V1 clips untouched.

Method: regex-retarget render.py's per-shot `dur = X if FINAL else Y` lines
(and shot06's loops count), exec the modified source, call one shot at a time;
save() names get a -long suffix via call-site rewrite.
"""
import pathlib
import re

SRC = pathlib.Path(__file__).parent.joinpath("render.py").read_text()
# target seconds = longest V3 run * 1.15 + margin (computed from timelineV3)
TARGETS = {
    "shot00": 26, "shot01": 24, "shot02": 39, "shot03": 44, "shot04": 57,
    "shot06": 45, "shot07": 19, "shot08": 30, "shot09": 35, "shot10": 61,
}

OUT = pathlib.Path(__file__).parent / "out"

def already_done(shot):
    # output name = original save name + -long; match by shot prefix
    return any(OUT.glob(f"{shot}-*-long.mp4"))

for shot, dur in TARGETS.items():
    if already_done(shot):
        print(f"== {shot} already done — skipped ==", flush=True)
        continue
    src = re.sub(r"dur = \d+ if FINAL else \d+", f"dur = {dur}", SRC)
    # shot06: loop count drives duration (4s/loop, same physical pace)
    src = re.sub(r"loops = \d+ if FINAL else \d+", f"loops = {max(1, round(dur / 4))}", src)
    # shot08: per-orbit draw seconds x 7 orbits; 3.6s -> 756f covers the 740f run
    src = re.sub(r"per = int\(\(3\.0 if FINAL else 2\.2\) \* FPS\)", "per = int(3.6 * FPS)", src)
    src = re.sub(r'save\(fig, update, frames, "(shot[0-9][^"]*)"', r'save(fig, update, frames, "\1-long"', src)
    ns = {"__name__": f"render_long_{shot}", "__file__": str(pathlib.Path(__file__).parent / "render.py")}
    exec(compile(src, "render.py", "exec"), ns)
    fn = ns.get(shot)
    if fn is None:
        print(f"!! no function named {shot} — skipped")
        continue
    print(f"== rendering {shot} at {dur}s ==", flush=True)
    fn()
print("ALL-LONG-DONE")
