path = 'run_shield_batch.py'
src = open(path, encoding='utf-8').read()

old_arg = '''    ap.add_argument("--gt-method", default="intersection")
    args = ap.parse_args()'''
new_arg = '''    ap.add_argument("--gt-method", default="intersection")
    ap.add_argument("--tile-timeout", type=int, default=180,
                     help="secondi max per una singola tile prima di considerarla bloccata (default 180)")
    args = ap.parse_args()'''
assert old_arg in src, "arg non trovato"
src = src.replace(old_arg, new_arg)

old_call = '''    if dataset == "floga":
        keys, nchg, nnrm = P.list_floga_keys(n_change, n_normal)
    else:
        keys, nchg, nnrm = P.list_activefire_keys(n_change, n_normal, gt_method)'''
assert old_call in src
# nessuna modifica qui, serviva solo per contesto

old_run = '''def run_dataset(dataset, repo, cfg_path, n_change, n_normal, gt_method, env):'''
new_run = '''def run_dataset(dataset, repo, cfg_path, n_change, n_normal, gt_method, env, tile_timeout=180):'''
assert old_run in src, "firma run_dataset non trovata"
src = src.replace(old_run, new_run)

old_subprocess = '''        # lancia il LORO main.py
        r = subprocess.run([sys.executable, "main.py", "--config", cfg_path],
                           cwd=repo, env=env, capture_output=True, text=True)
        pred, anom = read_pred_and_anom(visual, epoch)
        if pred is None:'''
new_subprocess = '''        # lancia il LORO main.py, con timeout: una tile che non risponde entro
        # tile_timeout secondi viene saltata invece di bloccare tutto il batch
        # (es. ciclo infinito in utils.otsu() quando max==min nella anomaly map)
        try:
            r = subprocess.run([sys.executable, "main.py", "--config", cfg_path],
                               cwd=repo, env=env, capture_output=True, text=True,
                               timeout=tile_timeout)
        except subprocess.TimeoutExpired:
            fail += 1
            if fail <= 3:
                tqdm.write(f"  [timeout] {key}: main.py non ha risposto entro {tile_timeout}s, salto la tile")
            pbar.set_postfix(ok=done, falliti=fail)
            continue
        pred, anom = read_pred_and_anom(visual, epoch)
        if pred is None:'''
assert old_subprocess in src, "blocco subprocess non trovato"
src = src.replace(old_subprocess, new_subprocess)

old_dispatch = '''        results.append(run_dataset(ds, args.repo, cfg, args.n_change, args.n_normal, args.gt_method, env))'''
new_dispatch = '''        results.append(run_dataset(ds, args.repo, cfg, args.n_change, args.n_normal, args.gt_method, env,
                                    tile_timeout=args.tile_timeout))'''
assert old_dispatch in src, "chiamata run_dataset non trovata"
src = src.replace(old_dispatch, new_dispatch)

open(path, 'w', encoding='utf-8').write(src)
print("OK: patch timeout applicata")
