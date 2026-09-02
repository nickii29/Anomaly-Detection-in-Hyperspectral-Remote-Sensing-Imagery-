import sys, shutil

PATH = "train_finetune_universat_activefire_semisupervised.py"
shutil.copy(PATH, PATH + ".bak2")

with open(PATH, "r", encoding="utf-8") as f:
    content = f.read()

def replace_once(content, old, new, label):
    n = content.count(old)
    if n != 1:
        print(f"[FAIL] {label}: expected 1 occurrence, found {n}")
        sys.exit(1)
    return content.replace(old, new, 1)

# ---------------------------------------------------------------------------
# 1) train_one_epoch: add grad_accum_steps + accumulate instead of stepping
#    the optimizer on every micro-batch.
# ---------------------------------------------------------------------------
OLD = '''def train_one_epoch(
    teacher: torch.nn.Module,  # unused; kept for signature parity
    student: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    center: torch.Tensor,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler,
    lambda_center: float,
    lambda_distill: float,
    lambda_anom: float,
    anom_margin: float,
    teacher_cache: Dict[str, torch.Tensor],
    cfg: "BackboneConfig",
    margin_only: bool = False,
) -> float:
    student.train()
    running_loss = 0.0
    num_batches = 0
    center_device = center.to(device)

    for batch in tqdm(
        loader,
        desc="Training (margin-only)" if margin_only else "Training",
        unit="batch", leave=False,
    ):
        labels_cpu = batch["label"]
        paths = batch["path"]
        optimizer.zero_grad(set_to_none=True)

        # _post mask: only _post tiles take part in center/margin losses.'''

NEW = '''def train_one_epoch(
    teacher: torch.nn.Module,  # unused; kept for signature parity
    student: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    center: torch.Tensor,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler,
    lambda_center: float,
    lambda_distill: float,
    lambda_anom: float,
    anom_margin: float,
    teacher_cache: Dict[str, torch.Tensor],
    cfg: "BackboneConfig",
    margin_only: bool = False,
    grad_accum_steps: int = 1,
) -> float:
    """Gradient accumulation: accumulate `grad_accum_steps` micro-batches of
    size `loader.batch_size` before calling optimizer.step(), so the
    EFFECTIVE batch size (batch_size * grad_accum_steps) can exceed what fits
    in GPU memory at once -- only one micro-batch's activations are ever held
    in memory, same as a plain single-batch step."""
    student.train()
    running_loss = 0.0
    num_batches = 0
    center_device = center.to(device)
    accum_counter = 0
    optimizer.zero_grad(set_to_none=True)

    for batch in tqdm(
        loader,
        desc="Training (margin-only)" if margin_only else "Training",
        unit="batch", leave=False,
    ):
        labels_cpu = batch["label"]
        paths = batch["path"]

        # _post mask: only _post tiles take part in center/margin losses.'''

content = replace_once(content, OLD, NEW, "train_one_epoch signature + zero_grad move")

OLD2 = '''        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)'''

NEW2 = '''        # Scale down so grads accumulated over `grad_accum_steps` micro-batches
        # approximate the gradient of one effective_batch = batch_size *
        # grad_accum_steps -sized batch, without extra memory.
        scaler.scale(loss / grad_accum_steps).backward()
        running_loss += loss.item()
        num_batches += 1
        accum_counter += 1

        if accum_counter == grad_accum_steps:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0

    # Flush a leftover partial accumulation group at the end of the loader.
    if accum_counter > 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    return running_loss / max(num_batches, 1)'''

content = replace_once(content, OLD2, NEW2, "train_one_epoch backward/step block")

# ---------------------------------------------------------------------------
# 2) Call site: pass grad_accum_steps=args.grad_accum_steps
# ---------------------------------------------------------------------------
OLD3 = '''            teacher_cache=teacher_cache, cfg=config,
            margin_only=margin_only,
        )'''
NEW3 = '''            teacher_cache=teacher_cache, cfg=config,
            margin_only=margin_only, grad_accum_steps=args.grad_accum_steps,
        )'''
content = replace_once(content, OLD3, NEW3, "train_one_epoch call site")

# ---------------------------------------------------------------------------
# 3) argparse: --grad-accum-steps
# ---------------------------------------------------------------------------
OLD4 = '''    parser.add_argument("--min-batch-size", type=int, default=2)'''
NEW4 = '''    parser.add_argument("--min-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Accumulate gradients over this many micro-batches "
                             "before each optimizer step, so the EFFECTIVE batch "
                             "size (--batch-size * --grad-accum-steps) can exceed "
                             "what fits in GPU memory at once. E.g. --batch-size 2 "
                             "--grad-accum-steps 2 approximates an effective batch "
                             "of 4 while only ever holding 2 samples in memory.")'''
content = replace_once(content, OLD4, NEW4, "argparse --grad-accum-steps")

# ---------------------------------------------------------------------------
# 4) Log the effective batch size at startup
# ---------------------------------------------------------------------------
OLD5 = '''    print(f"[INFO] Device: {device} | patch_size_m={patch_size_m} | img_size={img_size}")'''
NEW5 = '''    print(f"[INFO] Device: {device} | patch_size_m={patch_size_m} | img_size={img_size}")
    print(f"[INFO] Batch size: {batch_size} | grad_accum_steps: {args.grad_accum_steps} "
          f"| EFFECTIVE batch size: {batch_size * args.grad_accum_steps}")'''
content = replace_once(content, OLD5, NEW5, "effective batch size log line")

with open(PATH, "w", encoding="utf-8") as f:
    f.write(content)

print("[OK] gradient accumulation patch applied. Backup at", PATH + ".bak2")
