"""Spin-test reel with predictions: curves | brain morphing through each null | SMT prediction vs held-out target.

One cycle per selected null (spin rows 0-9 = training seeds 1-9, 42; data_load.seed_to_index), then the worst spin:
  - left: the CGE-distance cubic fits (spin_reel.curve_frame); the null's fit glows in as it is added
  - centre: inflated true brain -> sphere -> exact rotation -> Vasa reassignment -> null brain (spin_reel geometry)
  - right: that seed's SMT prediction on its own held-out regions (spatial split, fold 3, HCP FC), side by side with
    (left) the held-out target for that seed (right), r over the arrow between them; the prediction starts from the
    true-brain model and switches to the null-brain model during the reassignment (r updates). Each seed holds out different regions, so the target changes between cycles (cross-fade).
  - the worst spin was never used to train a model, so its cycle dims the matrices.
Predictions are the Ch4 cached runs (04_connection_embeddings/cache/models/<FC|UKBB>/smt_{true,null}_s<seed>f3_preds.npz;
null runs on the true run's regions), drawn in the Ch9 qualitative style via slide_matrices.py (network order, RdBu_r
+/-0.8, black frames). r = Pearson over the displayed off-diagonal cells.

  figures/slide/anim/<map>/<name>.{mp4,gif}   2800 x 1080 (spin_reel.py's 1920 x 1080 layout + an 880 px matrix strip)
Run from the repo root in vformer_env (sbatch for the full reel, ~20 min):
  bash notebooks/NI_talk/01_distance_trends/scripts/spin_reel_pred.sh --name reel_pred_rows0-9
  bash .../spin_reel_pred.sh --rows 9 --bogus -1 --name reel_pred_s42f3     # one illustrative null (seed 42, s42f3)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

import slide_matrices as smx  # noqa: E402
import spin_reel as rl  # noqa: E402
import spin_render as sr  # noqa: E402
from _shared.style import use_style  # noqa: E402

ROW_SEED = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 42}
CH4 = sr.CH.parent / '04_connection_embeddings' / 'cache' / 'models'
# canvas: the spin_reel.py layout unchanged on the left 1920 px (curves | brain, same boxes, titles and fonts), plus a
# matrix strip on the right, so the canvas is wider than 16:9
CURVE_BOX, CURVE_C, BRAIN_BOX, BRAIN_C = rl.CURVE_BOX, rl.CURVE_C, rl.BRAIN_BOX, rl.BRAIN_C
TITLE_Y, SUB_DY, CBAR_Y = rl.TITLE_Y, rl.SUB_DY, rl.CBAR_Y
STRIP = 880  # width of the matrix strip (px)
W = rl.W + STRIP
MAT, MAT_Y = 330, rl.BRAIN_C[1]  # matrix side (px), matrix row centre (level with the brain)
PAIR_X = rl.W + STRIP // 2 - 20  # centre of the side-by-side pair
GAP = 120  # gap between prediction and target (the arrow sits in it)
PRED_X, TARG_X = PAIR_X - GAP // 2 - MAT // 2, PAIR_X + GAP // 2 + MAT // 2
MCBAR_Y = MAT_Y + MAT // 2 + 140  # horizontal FC colourbar under the pair
NULL_C = rl.SEL_C


def mat_img(M):
    """One held-out block as a bare square image (Ch9 colours, black frame), MAT x MAT px."""
    fig = plt.figure(figsize=(4.4, 4.4), dpi=100)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.imshow(np.ma.masked_invalid(M), cmap=smx.qm.CMAP, norm=smx.qm.NORM, interpolation='nearest')
    smx.qm.frame(ax, 4.0)
    return rl.fit_into(rl.fig_img(fig), MAT, MAT)


def mat_cbar():
    fig = plt.figure(figsize=(5.4, 1.3), dpi=100)
    cax = fig.add_axes([0.1, 0.5, 0.8, 0.2])
    cb = fig.colorbar(plt.cm.ScalarMappable(smx.qm.NORM, smx.qm.CMAP), cax=cax, orientation='horizontal',
                      ticks=[-0.8, 0, 0.8])
    cb.ax.tick_params(length=4, width=1.2, labelsize=rl.FS['cbar_tick'])
    cb.outline.set_linewidth(1.0)
    cb.set_label('FC (r)', fontsize=rl.FS['cbar'], labelpad=2)
    return rl.fig_img(fig)


def seed_mats(target, seed, net):
    """(true pred, null pred, target) images + r for one seed's held-out block (regions of the true run)."""
    zt = np.load(CH4 / target / f'smt_true_s{seed}f3_preds.npz', allow_pickle=True)
    zn = np.load(CH4 / target / f'smt_null_s{seed}f3_preds.npz', allow_pickle=True)
    regs = smx.qm.net_sort(np.unique(smx.region_pairs(zt)), net)
    T, Pt = smx.block(zt, regs)
    _, Pn = smx.block(zn, regs)
    r = {}
    for k, P in (('true', Pt), ('null', Pn)):
        ok = np.isfinite(T) & np.isfinite(P)
        r[k] = np.corrcoef(T[ok], P[ok])[0, 1]
    return dict(true=mat_img(Pt), null=mat_img(Pn), target=mat_img(T), r=r, n=len(regs))


def dim(img, a=0.7):
    return Image.blend(img, Image.new('RGB', img.size, 'white'), a)


def main(a):
    t0 = time.time()
    use_style('slides')
    z = np.load(a.map, allow_pickle=True)
    spins = np.load(sr.SPH / 'spins.npz')
    Z = dict(np.load(sr.CH / 'cache' / f'null_curves_{a.curves}.npz'))
    _, net, _ = smx.pf.networks()
    mats = {row: seed_mats(a.target, ROW_SEED[row], net) for row in a.rows}
    for row in a.rows:
        print(f'row {row} (seed {ROW_SEED[row]}): r true {mats[row]["r"]["true"]:.2f} -> null {mats[row]["r"]["null"]:.2f}'
              f' ({mats[row]["n"]} held-out regions)', flush=True)
    h = sr.Hemi(z, subdiv=a.subdiv)
    sc = sr.Scene(h, size=(1300, 1000))
    sc.camera('lateral')
    rest = np.random.default_rng(0).choice(np.arange(10, len(Z['null_mean'])), 250, replace=False)
    title_f, sub_f = rl.font(rl.FS['title'], True), rl.font(rl.FS['sub'])
    r_f, lab_f = rl.font(42), rl.font(32, True)
    cbar_b, cbar_m = rl.colorbar_img(z), mat_cbar()
    frames = []

    def brain(pts, rgb, g=0.0, Rt=np.eye(3)):
        sc.set_points(pts), sc.set_rgb(rgb), sc.set_grid(g, Rt)
        return rl.fit_into(Image.fromarray(sc.shot()), *BRAIN_BOX)

    def emit(bimg, cimg, title, sub, accent, pred, targ, rtxt, rcol, plab, note=None):
        cv = Image.new('RGB', (W, rl.H), 'white')
        rl.paste_center(cv, rl.fit_into(cimg, *CURVE_BOX), *CURVE_C)
        rl.paste_center(cv, bimg, *BRAIN_C)  # (brain(): already fitted to BRAIN_BOX)
        rl.paste_center(cv, cbar_b, BRAIN_C[0], CBAR_Y)
        rl.paste_center(cv, pred, PRED_X, MAT_Y)  # prediction (left) <-> held-out target (right)
        rl.paste_center(cv, targ, TARG_X, MAT_Y)
        rl.paste_center(cv, cbar_m, PAIR_X, MCBAR_Y)
        d = ImageDraw.Draw(cv)
        d.text((BRAIN_C[0], TITLE_Y), title, fill=(NULL_C if accent is True else accent) if accent else '#222222',
               font=title_f, anchor='mm')
        if sub:
            d.text((BRAIN_C[0], TITLE_Y + SUB_DY), sub, fill='#555555', font=sub_f, anchor='mm')
        top = MAT_Y - MAT // 2
        if note:  # rejected spin: the note takes the r slot above the arrow
            d.text((PAIR_X, top - 40), note, fill=rl.BAD_C, font=lab_f, anchor='mm')
        else:
            d.text((PAIR_X, top - 40), rtxt, fill=rcol, font=r_f, anchor='mm')  # r over the arrow
            d.text((PAIR_X, MAT_Y), '↔', fill='#222222', font=rl.font(60), anchor='mm')
        d.text((PRED_X, MAT_Y + MAT // 2 + 32), plab, fill='#222222', font=lab_f, anchor='mm')
        d.text((TARG_X, MAT_Y + MAT // 2 + 32), 'Held-out target', fill='#222222', font=lab_f, anchor='mm')
        frames.append(cv)

    def steps(sec, speed):
        m = max(int(round(sec * a.fps * speed)), 2)
        return [i / (m - 1) for i in range(m)]

    first = mats[a.rows[0]]
    rt = lambda m: f'r = {m["r"]["true"]:.2f}'  # noqa: E731
    rn = lambda m: f'r = {m["r"]["null"]:.2f}'  # noqa: E731
    curve0 = rl.curve_frame(Z, rest, [], None)
    for _ in steps(0.9, 1):  # intro: folded true brain with the first seed's true-brain prediction
        emit(brain(h.fold, h.true_rgb), curve0, 'True brain', '', False, first['true'], first['target'], rt(first),
             '#222222', 'SMT, true brain')
    for t in steps(1.2, 1):
        e = sr.ease(t)
        emit(brain((1 - e) * h.fold + e * h.inf, h.true_rgb), curve0, 'True brain', '', False, first['true'],
             first['target'], rt(first), '#222222', 'SMT, true brain')
    cycle = list(a.rows) + ([a.bogus] if a.bogus is not None else [])
    done, bad, curve_prev = [], None, curve0
    for k, row in enumerate(cycle):
        sp = 1.0 if k == 0 else a.later_speed
        is_bad = a.bogus is not None and k == len(a.rows)
        col_ = rl.BAD_C if is_bad else True
        m = mats[a.rows[-1]] if is_bad else mats[row]
        R, perm = sr.spin(spins, row)
        col, order = sr.vasa_order(h.centroids, R)
        assert (col == perm[:200]).all(), 'Vasa order does not reproduce the stored spin'
        slerp = Slerp([0, 1], Rotation.from_matrix([np.eye(3), R.T]))
        nul, rot_end = h.null_rgb(perm), h.rotated_rgb(R)
        when = np.empty(200)
        when[order] = np.linspace(0, 1, 200)
        title = f'Null rank: {row + 1:,}' + (' (rejected)' if is_bad else '')
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        sub = f'Rotation {ang:.0f}°, then local parcel reassignment'
        cur = [rl.curve_frame(Z, rest, done, row, a_, rl.BAD_C if is_bad else rl.SEL_C) for a_ in np.linspace(0, 1, 6)]
        if is_bad:  # no model was trained on the rejected spin: dim the matrices
            P0, P1, Tg = dim(m['null']), dim(m['null']), dim(m['target'])
            r0 = r1 = ''
            lab0 = lab1 = ''
            note = 'No model trained'
        else:
            P0, P1, Tg, r0, r1, lab0, lab1, note = (m['true'], m['null'], m['target'], rt(m), rn(m), 'SMT, true brain',
                                                     'SMT, null brain', None)
        for t in steps(0.9, sp):  # inflated -> sphere
            e = sr.ease(t)
            emit(brain((1 - e) * h.inf + e * h.sph, h.true_rgb, max(0, (t - 0.6) / 0.4)), curve_prev, title, sub, col_,
                 P0, Tg, r0, '#222222', lab0, note)
        for t in steps(a.rot_s, sp):  # exact rotation
            Rt = slerp([sr.ease(t)]).as_matrix()[0].T
            emit(brain(h.sph, h.rotated_rgb(Rt), 1, Rt), curve_prev, title, sub, col_, P0, Tg, r0, '#222222', lab0, note)
        for t in steps(a.snap_s, sp):  # reassignment; the null's fit glows in and the prediction switches to the null model
            av = sr.ease(np.clip((t - 0.1 - 0.7 * when) / 0.2, 0, 1))
            av = np.where(h.lab >= 0, av[np.maximum(h.lab, 0)], 1.0)[:, None]
            e = sr.ease(t)
            emit(brain(h.sph, h.with_border((1 - av) * rot_end + av * nul, sr.ease(t / 0.1)), 1 - t, R),
                 cur[int(round(e * 5))], title, sub, col_, Image.blend(P0, P1, e), Tg, r1 if e > 0.5 else r0,
                 NULL_C if e > 0.5 else '#222222', lab1 if e > 0.5 else lab0, note)
        for t in steps(0.9, sp):  # sphere -> null brain
            e = sr.ease(t)
            emit(brain((1 - e) * h.sph + e * h.inf, h.with_border(nul, 1 - e)), cur[-1], title, sub, col_, P1, Tg, r1,
                 NULL_C, lab1, note)
        null_brain = brain(h.inf, nul)
        for _ in steps(a.hold_s, sp):
            emit(null_brain, cur[-1], title, sub, col_, P1, Tg, r1, NULL_C, lab1, note)
        if is_bad:
            bad = row
        else:
            done.append(row)
            last_sub = sub
        curve_prev = rl.curve_frame(Z, rest, done, None, bad=bad)
        if k < len(cycle) - 1:  # back to the true brain; the next seed's true prediction and target fade in
            nxt = cycle[k + 1]
            nb = a.bogus is not None and k + 1 == len(a.rows)
            mn = mats[a.rows[-1]] if nb else mats[nxt]
            P2, T2 = (dim(mn['null']), dim(mn['target'])) if nb else (mn['true'], mn['target'])
            for t in steps(0.5, sp):
                e = sr.ease(t)
                emit(brain(h.inf, (1 - e) * nul + e * h.true_rgb), curve_prev if e > 0.5 else cur[-1], title, sub, col_,
                     Image.blend(P1, P2, e), Image.blend(Tg, T2, e), r1 if e < 0.5 else ('' if nb else rt(mn)),
                     NULL_C if e < 0.5 else '#222222', lab1 if e < 0.5 else ('' if nb else 'SMT, true brain'),
                     note if e < 0.5 else ('No model trained' if nb else None))
        print(f'row {row} done ({time.time() - t0:.0f} s, {len(frames)} frames)', flush=True)
    rT = np.mean([mats[r]['r']['true'] for r in a.rows])
    rN = np.mean([mats[r]['r']['null'] for r in a.rows])
    last = mats[a.rows[-1]]
    if len(a.rows) == 1:  # single illustrative null (e.g. s42f3): end on that null with both r values
        end = (f'Null rank: {a.rows[0] + 1:,}', last_sub,
               f'r: {last["r"]["true"]:.2f} true → {last["r"]["null"]:.2f} null')
    else:
        end = (f'Top {len(a.rows)} nulls', 'of 10k spins, ranked by curve-fit error and spin cost',
               f'Mean r: {rT:.2f} true → {rN:.2f} null')
    for _ in steps(2.2, 1):
        emit(null_brain, curve_prev, end[0], end[1], False, last['null'], last['target'], end[2], '#222222',
             'SMT, null brain')
    out = sr.CH / 'figures' / 'slide' / 'anim' / Path(a.map).stem / a.name
    sr.write_movie(frames, out, a.fps)
    sr.T['total'] = time.time() - t0
    print('timings (s): ' + ', '.join(f'{k} {v:.1f}' for k, v in sr.T.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', default=str(sr.CH / 'cache' / 'maps' / 'sa_gene.npz'))
    ap.add_argument('--rows', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--target', choices=['FC', 'UKBB'], default='FC', help='Ch4 cache folder (FC = HCP FC)')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--rot-s', type=float, default=1.4)
    ap.add_argument('--snap-s', type=float, default=1.3)
    ap.add_argument('--hold-s', type=float, default=0.9)
    ap.add_argument('--later-speed', type=float, default=0.75)
    ap.add_argument('--subdiv', type=int, default=1)
    ap.add_argument('--curves', default='full_bin5mm_archivebins')
    ap.add_argument('--bogus', type=int, default=9999, help='spin row shown last as a rejected null (-1: none)')
    ap.add_argument('--name', default='reel_pred_rows0-9')
    args = ap.parse_args()
    args.bogus = None if args.bogus < 0 else args.bogus
    main(args)
