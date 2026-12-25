"""Self-play PPO for the Mortal local rules; this is how the released model was trained.

Each iteration:
  1. Generate on-policy games with the current policy sampled at temperature T:
     pure self-play (one deal per game) and trainee vs 3x heuristic_v2.
  2. Load all trainee trajectories with horse-normalized rewards.
  3. Fit a value head on frozen features, compute GAE advantages.
  4. PPO update of the temperature-scaled policy.
  5. Evaluate the greedy checkpoint against v2 on a fixed development battery.

Run from `mortal/`:  python -m ppo.train
Every knob is an `SP_*` environment variable; `ppo/iter13.sh` lists the settings
of the released model. Outputs go to SP_WORKDIR (default `<repo>/runs/ppo`).
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from ppo.dataset import load_dataset
from ppo.policy import DEVICE as DEV, load_checkpoint, save_checkpoint, temp_probs

MORTAL_DIR = str(Path(__file__).resolve().parents[1])
WORKDIR = os.path.abspath(os.environ.get('SP_WORKDIR', os.path.join(MORTAL_DIR, '../runs/ppo')))
INIT = os.path.abspath(os.environ.get('SP_INIT', os.path.join(MORTAL_DIR, 'mortal.pth')))

ITERS = int(os.environ.get('SP_ITERS', '8'))
SELF_GAMES = int(os.environ.get('SP_SELF_GAMES', '8000'))
V2_GAMES = int(os.environ.get('SP_V2_GAMES', '8000'))
TEMP = float(os.environ.get('SP_TEMP', '2.5'))
LR = float(os.environ.get('SP_LR', '1e-5'))
EPOCHS = int(os.environ.get('SP_EPOCHS', '2'))
BS = int(os.environ.get('SP_BS', '2048'))
CLIP = float(os.environ.get('SP_CLIP', '0.2'))
# >0 caps the loss of a very bad action at -DUAL_CLIP * advantage.
DUAL_CLIP = float(os.environ.get('SP_DUAL_CLIP', '0'))
ENT = float(os.environ.get('SP_ENT', '0.003'))
VALUE_EPOCHS = int(os.environ.get('SP_VALUE_EPOCHS', '3'))
VALUE_LR = float(os.environ.get('SP_VALUE_LR', '1e-3'))
SEED_START = int(os.environ.get('SP_SEED_START', '600000'))
KEY = int(os.environ.get('SP_KEY', '0x51F7'), 0)
DEV_SEEDS = int(os.environ.get('SP_DEV_SEEDS', '1000'))
DEV_START = int(os.environ.get('SP_DEV_START', '210000'))
DEV_KEY = int(os.environ.get('SP_DEV_KEY', '0xD00D'), 0)
EVAL_EVERY = int(os.environ.get('SP_EVAL_EVERY', '1'))
GEN_WORKERS_SELF = int(os.environ.get('SP_GEN_WORKERS_SELF', '4'))
GEN_WORKERS_V2 = int(os.environ.get('SP_GEN_WORKERS_V2', '8'))
EVAL_WORKERS = int(os.environ.get('SP_EVAL_WORKERS', '4'))
RESUME = os.environ.get('SP_RESUME', '') == '1'
LOG_PATH = os.path.join(WORKDIR, 'train.log')
META_PATH = os.path.join(WORKDIR, 'meta.json')

torch.backends.cudnn.benchmark = True


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOG_PATH, 'a') as f:
        f.write(line + '\n')


def generate_sharded(kind, path, logdir, games, seed_start, key, temp):
    shutil.rmtree(logdir, ignore_errors=True)
    # Self-play gives all four seats to the trainee, so rotating them over the
    # same deal would only repeat it: use one game per seed.
    total_seeds = games if kind == 'self' else games // 4
    nw = GEN_WORKERS_V2 if kind == 'v2' else GEN_WORKERS_SELF
    n = max(1, min(nw, total_seeds))
    base = total_seeds // n
    rem = total_seeds % n
    procs = []
    cur = seed_start
    t0 = time.time()
    for i in range(n):
        ns = base + (1 if i < rem else 0)
        if ns == 0:
            continue
        cmd = [sys.executable, '-m', 'ppo.generate', kind, path, str(cur), str(ns),
               hex(key), logdir, str(temp)]
        procs.append(subprocess.Popen(cmd, cwd=MORTAL_DIR))
        cur += ns
    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise SystemExit(f'gen worker failed kind={kind} rc={rc}')
    return time.time() - t0


class ValueHead(nn.Module):
    def __init__(self, fin=1024, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(fin, hid), nn.Mish(), nn.Linear(hid, 1))

    def forward(self, phi):
        return self.net(phi).squeeze(-1)


def train_ppo(init_path, obs, act, mask, ret, traj_lengths):
    t_all = time.time()
    GAE_LAMBDA = float(os.environ.get('SP_GAE_LAMBDA', '0.95'))
    VF_COEF = float(os.environ.get('SP_VF_COEF', '0.1'))
    obs_t = torch.from_numpy(obs)
    mask_t = torch.from_numpy(mask)
    act_t = torch.from_numpy(act).long()
    ret_raw = np.asarray(ret, dtype=np.float32)
    mean_r = float(ret_raw.mean()); std_r = float(ret_raw.std()) + 1e-6
    ret_norm = (ret_raw - mean_r) / std_r
    ret_t = torch.as_tensor(ret_norm, dtype=torch.float32, device=DEV)
    n = len(obs)
    log(f'  [data] n={n:,} obs={obs.nbytes/1e9:.1f}GB')

    # --- old snapshot: features + old logp ---
    old_b, old_h, _ = load_checkpoint(init_path)
    old_b = old_b.to(DEV).eval(); old_h = old_h.to(DEV).eval()
    for p in list(old_b.parameters()) + list(old_h.parameters()):
        p.requires_grad_(False)
    t0 = time.time()
    phi_all = torch.empty((n, 1024), dtype=torch.float16, device=DEV)
    old_logp = torch.empty(n, dtype=torch.float32, device=DEV)
    chunk = int(os.environ.get('SP_CHUNK', '1024'))
    lowp = 0
    with torch.inference_mode():
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            o = torch.as_tensor(obs[s:e], device=DEV).to(torch.float32)
            m = torch.as_tensor(mask[s:e], device=DEV)
            a = act_t[s:e].to(DEV)
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=True):
                phi = old_b(o)
                p = old_h(phi, m).float()
            q = temp_probs(p, m, TEMP)
            lp = torch.log(q.gather(1, a[:, None]).squeeze(1).clamp_min(1e-30))
            old_logp[s:e] = lp
            phi_all[s:e] = phi.float().half()
            lowp += int((lp < -18).sum())
    log(f'  [old] phi+logp {time.time()-t0:.1f}s lowp={lowp} ({lowp/n:.5f}) '
        f'logp_mean={float(old_logp.mean()):.4f}')

    # --- value baseline on frozen old features ---
    t0 = time.time()
    value = ValueHead().to(DEV)
    try:
        stv = torch.load(init_path, weights_only=True, map_location='cpu')
        if 'value_net' in stv:
            value.load_state_dict(stv['value_net'])
            log('  [value] warm-started from checkpoint value_net')
    except Exception as ex:
        log(f'  [value] no warm-start: {ex}')
    opt_v = optim.AdamW(value.parameters(), lr=VALUE_LR)
    vbs = 8192
    for ep in range(VALUE_EPOCHS):
        perm = torch.randperm(n, device=DEV)
        tot = 0.0
        for s in range(0, n, vbs):
            idx = perm[s:s + vbs]
            phi = phi_all[idx].float()
            target = ret_t[idx]
            pred = value(phi)
            loss = ((pred - target) ** 2).mean()
            opt_v.zero_grad(set_to_none=True)
            loss.backward(); opt_v.step()
            tot += float(loss.detach()) * len(idx)
    with torch.inference_mode():
        val = torch.empty(n, dtype=torch.float32, device=DEV)
        for s in range(0, n, vbs):
            e = min(n, s + vbs)
            val[s:e] = value(phi_all[s:e].float())
        ev = 1.0 - float(((ret_t - val) ** 2).mean() / ret_t.var())
    val_np = val.detach().cpu().numpy().astype(np.float64)
    ret_np = ret_norm.astype(np.float64)
    adv_np = np.empty(n, dtype=np.float32)
    pos = 0
    for L in traj_lengths:
        R = float(ret_np[pos + L - 1])
        gae = 0.0
        for t in range(L - 1, -1, -1):
            v_t = float(val_np[pos + t])
            v_next = float(val_np[pos + t + 1]) if t + 1 < L else 0.0
            r = R if t == L - 1 else 0.0
            delta = r + v_next - v_t
            gae = delta + GAE_LAMBDA * gae
            adv_np[pos + t] = gae
        pos += L
    assert pos == n, (pos, n)
    val_target_np = adv_np + val_np.astype(np.float32)
    avg_traj_len = n / max(1, len(traj_lengths))
    raw_adv = torch.from_numpy(adv_np).to(DEV)
    adv = raw_adv / (raw_adv.std() + 1e-6)
    val_target = torch.from_numpy(val_target_np).to(DEV)
    log(f'  [value+gae] {time.time()-t0:.1f}s EV={ev:.4f} lambda={GAE_LAMBDA} '
        f'adv_std_raw={float(raw_adv.std()):.3f} mean_traj_len={avg_traj_len:.1f}')
    del phi_all, old_b, old_h
    torch.cuda.empty_cache()

    # --- PPO update ---
    b, h, cfg = load_checkpoint(init_path)
    b = b.to(DEV); h = h.to(DEV)
    value = value.to(DEV)
    params = list(b.parameters()) + list(h.parameters()) + list(value.parameters())
    opt = optim.AdamW(params, lr=LR, betas=(0.9, 0.999), weight_decay=0.1)
    t0 = time.time()
    steps = 0
    def batch_stream(perm):
        q = queue.Queue(maxsize=3)
        def producer():
            try:
                for s0 in range(0, n, BS):
                    idx_np = perm[s0:s0 + BS].numpy()
                    q.put((idx_np, obs[idx_np], mask[idx_np]))
            except Exception as ex:
                q.put(ex)
            finally:
                q.put(None)
        th = threading.Thread(target=producer, daemon=True)
        th.start()
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
        th.join()

    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        tot_loss = tot_kl = tot_clip = tot_ent = 0.0
        tot_v = 0.0
        nb = 0
        for idx_np, o_np, m_np in batch_stream(perm):
            o = torch.as_tensor(o_np, device=DEV).to(torch.float32)
            m = torch.as_tensor(m_np, device=DEV)
            idx_t = torch.from_numpy(idx_np).to(DEV)
            a = act_t[idx_np].to(DEV)
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=True):
                phi = b(o)
                p = h(phi, m).float()
            v_pred = value(phi.float())
            q = temp_probs(p, m, TEMP)
            logq = torch.log(q.clamp_min(1e-30))
            logp = logq.gather(1, a[:, None]).squeeze(1)
            ent = -(q * logq).sum(-1)
            old_lp = old_logp[idx_t]
            A = adv[idx_t]
            logratio = logp - old_lp
            ratio = logratio.exp()
            l1 = ratio * A
            l2 = ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * A
            min_loss = torch.min(l1, l2)
            if DUAL_CLIP > 0:
                min_loss = torch.where(A < 0, torch.max(min_loss, DUAL_CLIP * A), min_loss)
            ppo_loss = -min_loss.mean() - ENT * ent.mean()
            v_loss = ((v_pred - val_target[idx_t]) ** 2).mean()
            loss = ppo_loss + VF_COEF * v_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.inference_mode():
                kl = ((ratio - 1.0) - logratio).mean()
                cf = ((ratio - 1.0).abs() > CLIP).float().mean()
            tot_loss += float(ppo_loss.detach()); tot_kl += float(kl)
            tot_clip += float(cf); tot_ent += float(ent.detach().mean())
            tot_v += float(v_loss.detach())
            nb += 1; steps += 1
        log(f'  [ppo] ep {ep+1}/{EPOCHS} loss={tot_loss/nb:.4f} vloss={tot_v/nb:.4f} '
            f'kl={tot_kl/nb:.5f} clip={tot_clip/nb:.4f} ent={tot_ent/nb:.4f}')
    log(f'  [ppo] update {time.time()-t0:.1f}s steps={steps} total={time.time()-t_all:.1f}s')
    return b, h, value, cfg


def eval_vs_v2(path, seeds, start, key, save_json=None, workers=None):
    workers = EVAL_WORKERS if workers is None else workers
    workers = max(1, min(workers, seeds))
    base = seeds // workers
    rem = seeds % workers
    tag = f'fast_{int(time.time()*1000)}_{os.getpid()}'
    files = []
    procs = []
    cur = start
    t0 = time.time()
    for i in range(workers):
        ns = base + (1 if i < rem else 0)
        if ns == 0:
            continue
        fn = os.path.join(WORKDIR, f'_ev_{tag}_{i}.json')
        files.append(fn)
        cmd = [sys.executable, '-m', 'ppo.evaluate', path, 'v2', str(cur), hex(key),
               str(ns), fn]
        procs.append(subprocess.Popen(cmd, cwd=MORTAL_DIR))
        cur += ns
    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise SystemExit(f'eval worker failed rc={rc}')
    win = np.zeros(seeds); net = np.zeros(seeds); dec = np.zeros(seeds)
    pos = 0
    for fn in files:
        with open(fn) as f:
            d = json.load(f)
        n = len(d['win'])
        win[pos:pos+n] = d['win']; net[pos:pos+n] = d['net']; dec[pos:pos+n] = d['dec']
        pos += n
        try:
            os.remove(fn)
        except OSError:
            pass
    assert pos == seeds, (pos, seeds)
    n = seeds * 4
    mean_win = win.mean(); mean_net = net.mean(); mean_dec = dec.mean()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, seeds, (2000, seeds))
    boot_net = net[idx].mean(1)
    lo, hi = np.percentile(boot_net, [2.5, 97.5])
    log(f'  [eval vs v2] seeds={seeds} games={n} win={mean_win:.4f} '
        f'parity={mean_dec/4:.4f} draw={1-mean_dec:.3f} '
        f'net={mean_net:+.4f} [{lo:+.4f},{hi:+.4f}] ({time.time()-t0:.1f}s)')
    out = {'seed_start': start, 'key': key, 'seeds': seeds,
           'win': win.tolist(), 'net': net.tolist(), 'dec': dec.tolist()}
    if save_json:
        with open(save_json, 'w') as f:
            json.dump(out, f)
    return win, net, dec


def paired_eval(name, path, base_json, seeds, start, key):
    fn = os.path.join(WORKDIR, f'eval_{name}.json')
    win, net, dec = eval_vs_v2(path, seeds, start, key, save_json=fn)
    if os.path.exists(base_json):
        with open(base_json) as f:
            base = json.load(f)
        if base.get('seed_start') == start and base.get('key') == key and base.get('seeds') == seeds:
            bnet = np.asarray(base['net'])
            bwin = np.asarray(base['win'])
            dn = net - bnet
            dw = win - bwin
            rng = np.random.default_rng(1)
            idx = rng.integers(0, seeds, (2000, seeds))
            bn = dn[idx].mean(1); bw = dw[idx].mean(1)
            ln, hn = np.percentile(bn, [2.5, 97.5])
            lw, hw = np.percentile(bw, [2.5, 97.5])
            log(f'  [paired vs base] d_net={dn.mean():+.4f} [{ln:+.4f},{hn:+.4f}] '
                f'd_win={dw.mean():+.4f} [{lw:+.4f},{hw:+.4f}]')
    return win, net, dec


def main():
    os.makedirs(WORKDIR, exist_ok=True)
    version = load_checkpoint(INIT)[2]['control']['version']
    cur = INIT
    seed_cursor = SEED_START
    start_iter = 1
    if RESUME and os.path.exists(META_PATH):
        with open(META_PATH) as f:
            m = json.load(f)
        start_iter = m['next_iter']; seed_cursor = m['seed_cursor']; cur = m['current']
        log(f'=== resume at iter {start_iter} current={cur} seed_cursor={seed_cursor} ===')
    else:
        with open(META_PATH, 'w') as f:
            json.dump({'next_iter': 1, 'seed_cursor': seed_cursor, 'current': cur}, f)
        log(f'=== start self-play PPO iters={ITERS} self={SELF_GAMES} v2={V2_GAMES} '
            f'T={TEMP} lr={LR} epochs={EPOCHS} bs={BS} ent={ENT} ===')

    base_dev_json = os.path.join(WORKDIR, 'eval_base_dev.json')
    need_base = True
    if os.path.exists(base_dev_json):
        try:
            with open(base_dev_json) as f:
                bj = json.load(f)
            need_base = not (bj.get('seed_start') == DEV_START and
                             bj.get('key') == DEV_KEY and
                             bj.get('seeds') == DEV_SEEDS)
        except Exception:
            need_base = True
    if need_base:
        log('=== evaluate initial baseline on dev battery ===')
        eval_vs_v2(INIT, DEV_SEEDS, DEV_START, DEV_KEY, save_json=base_dev_json)

    for it in range(start_iter, ITERS + 1):
        log(f'\n=== iteration {it}/{ITERS} ===')
        snap = os.path.join(WORKDIR, f'policy_iter{it}.pth')
        if cur != snap:
            shutil.copy(cur, snap)
        self_dir = os.path.join(WORKDIR, 'logs_self')
        v2_dir = os.path.join(WORKDIR, 'logs_v2')
        n_self = SELF_GAMES if SELF_GAMES % 4 == 0 else SELF_GAMES // 4 * 4
        n_v2 = V2_GAMES if V2_GAMES % 4 == 0 else V2_GAMES // 4 * 4
        t0 = time.time()
        dt_self = generate_sharded('self', snap, self_dir, n_self, seed_cursor, KEY, TEMP)
        seed_cursor += n_self
        dt_v2 = generate_sharded('v2', snap, v2_dir, n_v2, seed_cursor, KEY, TEMP)
        seed_cursor += n_v2 // 4
        log(f'  [gen] self {n_self}g {dt_self:.1f}s ({n_self/dt_self:.1f}/s), '
            f'v2 {n_v2}g {dt_v2:.1f}s ({n_v2/dt_v2:.1f}/s)')

        obs, act, mask, ret, traj_lengths, stats = load_dataset([self_dir, v2_dir], version)
        log(f'  [load] {stats}')
        b, h, value, cfg = train_ppo(snap, obs, act, mask, ret, traj_lengths)
        out = os.path.join(WORKDIR, f'iter{it}.pth')
        save_checkpoint(out, b, h, value, cfg)
        del obs, act, mask, ret, traj_lengths, b, h, value
        torch.cuda.empty_cache()
        log(f'  [save] {out}')

        if EVAL_EVERY and it % EVAL_EVERY == 0:
            paired_eval(f'iter{it}', out, base_dev_json, DEV_SEEDS, DEV_START, DEV_KEY)
        cur = out
        with open(META_PATH, 'w') as f:
            json.dump({'next_iter': it + 1, 'seed_cursor': seed_cursor, 'current': cur}, f)
    log('=== all done ===')


if __name__ == '__main__':
    main()
