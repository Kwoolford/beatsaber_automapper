"""A simulated player plays the map (Robo-Saber, MIT, https://github.com/namheegordonkim/robo-saber): see where both hands are between the notes.

    PY=$ROBO_SABER/.venv/bin/python
    $PY agent_mapper/playthrough.py play MAP.zip ExpertPlus --out DIR [--player 0]     # once per map version, needs the GPU
    $PY agent_mapper/playthrough.py film DIR/p0.npz 48-51 --bpm 123 --phase 0.03       # stills on every eighth, with the path in between

It learned from recordings of real players, so it swings like one: it is a body to look at, not a score to chase. Where it stumbles, ask whether you would.
Runs in Robo-Saber's own environment, never in this repo's. The map stays on this machine; only the sample players' public maps are fetched from BeatSaver.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import pathlib
import shutil
import sys

import numpy as np

HOME = pathlib.Path(os.environ.get("ROBO_SABER", pathlib.Path(__file__).resolve().parents[2] / "third_party/robo-saber"))


def play(a) -> None:
    zp, out = pathlib.Path(a.zip).resolve(), pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(HOME)
    sys.path[:0] = [str(HOME), str(HOME / "robo-saber")]
    import generate as G
    import torch
    from beaty_common.eval_utils import get_njs
    from beaty_common.torch_nets import MapTensors, ReplayTensors
    from vendor.torch_saber import PlayerMotion, SaberSimulation, TorchSaber

    real = torch.load
    torch.load = lambda *x, **k: real(*x, **{**k, "weights_only": True})      # the bundle holds only tensors and settings: never unpickle code
    np.random.seed(a.player)
    torch.manual_seed(a.player)
    models = G.load_models(str(HOME / "models/pretrained.pkl"))
    key = "LOCAL" + hashlib.sha1(zp.read_bytes() + b"player%d" % a.player).hexdigest()[:20].upper()
    local = HOME / G.BEATSAVER_DIR / f"{key}.zip"
    local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(zp, local)
    # the sample player's replays, in the shape generate() expects from its download
    import io
    import tarfile
    buf, names = io.BytesIO(), []
    from vendor.xror.xror import XROR
    with tarfile.open(fileobj=buf, mode="w") as t:
        for f in sorted(glob.glob(f"data/players/{a.player}/*.xror")):
            t.add(f, arcname=os.path.basename(f))
            names.append(os.path.basename(f))
    pid = str(XROR.unpack(open(f, "rb").read()).data["info"]["user"]["id"])
    G.player_tar_cache[pid] = {"bytes": buf.getvalue(), "member_names": names}
    try:
        got = G.generate(models, G.TargetRequest(key, a.diff, pid, 0, str(local)))
        if got is None:
            raise SystemExit("no usable replay for this player")
        beatmap, info, dur = G.open_beatmap_from_bsmg_or_boxrr(str(local), None, a.diff)
        notes, bombs, walls = G.get_cbo_np(beatmap, info)
    finally:
        local.unlink(missing_ok=True)
    traj = got.trajectory.to("cuda", torch.float32)
    ts = np.arange(0, dur, 1 / 60)[:traj.shape[2]]
    traj = traj[:, :, :len(ts)]
    c = G.nanpad_collate_fn([[{"notes_np": notes, "bombs_np": bombs, "obstacles_np": walls, "timestamps": ts}]])
    c = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in c.items()}
    from beaty_common.data_utils import sample_for_evaluation
    m = sample_for_evaluation(c["notes_np"], c["bombs_np"], c["obstacles_np"], c["timestamps"], c["lengths"], len(ts), 1, 512, 1, 4.0, 80, -0.5)
    rep = ReplayTensors(m.notes[:, None], m.bombs[:, None], m.obstacles[:, None], note_ids=m.note_ids[:, None], bomb_ids=m.bomb_ids[:, None], obstacle_ids=m.obstacle_ids[:, None])
    masks = TorchSaber.simulate(SaberSimulation(PlayerMotion(traj[:, :, [0]], traj), rep, MapTensors(c["notes_np"], c["bombs_np"], c["obstacles_np"]), get_njs(info, a.diff, "Standard")), batch_size=512)
    good = masks.notes.good_cut[0, 0].any(1).any(0).numpy()                    # time x saber x note
    from vendor.torch_saber.torch_saber import quat_rotate, sixd_to_quat, unity_to_zup
    xyz, q = unity_to_zup(traj[..., :3], sixd_to_quat(traj[..., 3:]))
    tip = xyz + quat_rotate(q.contiguous(), torch.tensor([1.0, 0, 0], device=xyz.device).expand(xyz.shape).contiguous())
    grid = TorchSaber.get_note_geometry(torch.tensor([[[[[0, 0, 0, x, y, 0, 8, 0] for x in range(4) for y in range(3)]]]], dtype=torch.float, device="cuda"), 1.0, 2).vertices.mean(-2)[0, 0, 0].cpu().numpy()
    p = out / f"p{a.player}.npz"
    np.savez_compressed(p, t=ts, grip=xyz[0, 0].cpu().numpy(), tip=tip[0, 0].cpu().numpy(), notes=notes, good=good, grid=grid.reshape(4, 3, 3))
    print(f"played: {p}; {int(good.sum())} of {len(notes)} blocks cut cleanly")


def film(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(a.npz)
    t, grip, tip, N, good, grid = (z[k] for k in ("t", "grip", "tip", "notes", "good", "grid"))
    spb = 60 / a.bpm
    b0, b1 = (int(x) for x in a.bars.split("-"))
    s = np.sign(grid[3, 0, 1] - grid[0, 0, 1])                                  # left lane on the left
    X, Y = (lambda p: p[..., 1] * s), (lambda p: p[..., 2])
    arrow = [(0, 1), (0, -1), (-1, 0), (1, 0), (-.7, .7), (.7, .7), (-.7, -.7), (.7, -.7), (0, 0)]
    col = ("#e0344f", "#2f8fe0")
    n = b1 - b0 + 1
    fig, ax = plt.subplots(n, 8, figsize=(17, 2.15 * n), squeeze=False, facecolor="#0d0e14")
    for i in range(n):
        for j in range(8):
            A = ax[i][j]
            now = a.phase + ((b0 + i - 1) * 4 + j / 2) * spb
            A.set_facecolor("#0d0e14")
            for x in range(4):
                for y in range(3):
                    A.plot(X(grid[x, y]), Y(grid[x, y]), "s", ms=15, mfc="none", mec="#2a2d3a")
            for k, nt in enumerate(N):
                d = nt[0] - now
                if -.02 < d < spb / 2 - .02:
                    g, c = grid[int(nt[3]), int(nt[4])], int(nt[5])
                    A.plot(X(g), Y(g), "s", ms=15, mfc=col[c] if d < .02 else "none", mec=col[c], alpha=.75, mew=1.6)
                    u = arrow[int(nt[6])]
                    A.annotate("", (X(g) + .13 * u[0], Y(g) + .13 * u[1]), (X(g) - .13 * u[0], Y(g) - .13 * u[1]), arrowprops=dict(arrowstyle="-|>", color="white", lw=1.3))
                    if not good[k]:
                        A.plot(X(g), Y(g), "x", ms=13, color="#ffd23f", mew=2)
            w = (t >= now - spb / 2) & (t <= now + 1 / 120)
            for c in (0, 1):
                P = tip[w, 1 + c]
                if len(P) < 2:
                    continue
                for k in range(len(P) - 1):
                    A.plot(X(P[k:k + 2]), Y(P[k:k + 2]), color=col[c], lw=1 + 2.4 * k / len(P), alpha=.35 + .6 * k / len(P))
                h = grip[w, 1 + c][-1]
                A.plot([X(h), X(P[-1])], [Y(h), Y(P[-1])], color="#d8dbe6", lw=1.2, alpha=.8)
                A.plot(X(h), Y(h), "o", ms=5, color=col[c])
            if not w.any():
                A.axis("off")
                continue
            H = grip[w, 0][-1]
            A.plot(X(H), Y(H), "o", ms=11, mfc="none", mec="#7f8596")
            A.set_xlim(-1.5, 1.5)
            A.set_ylim(.1, 2.5)
            A.set_aspect("equal")
            A.set_xticks([])
            A.set_yticks([])
            A.set_title(f"{b0 + i}.{j // 2 + 1}.{j % 2 * 2}", color="white", fontsize=9, loc="left", pad=2)
    fig.tight_layout(pad=.4)
    out = pathlib.Path(a.npz).with_name(pathlib.Path(a.npz).stem + f"_{b0:03d}-{b1:03d}.png")
    fig.savefig(out, dpi=80, facecolor=fig.get_facecolor())
    print(out)
    miss = [N[k] for k in range(len(N)) if not good[k]]
    adr = [(m[0] - a.phase) / spb for m in miss]
    print("stumbles in these bars:", ", ".join(f"{int(b // 4) + 1}.{int(b % 4) + 1}.{round(b % 1 * 4)} {'LR'[int(m[5])]}" for b, m in zip(adr, miss) if b0 - 1 <= (b + .1) // 4 <= b1 - 1) or "none")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("play")
    p.add_argument("zip")
    p.add_argument("diff")
    p.add_argument("--out", required=True)
    p.add_argument("--player", type=int, default=0)
    p.set_defaults(f=play)
    p = sub.add_parser("film")
    p.add_argument("npz")
    p.add_argument("bars")
    p.add_argument("--bpm", type=float, required=True)
    p.add_argument("--phase", type=float, default=0.0)
    p.set_defaults(f=film)
    a = ap.parse_args()
    a.f(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
