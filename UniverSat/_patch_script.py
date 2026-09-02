import re, sys, shutil

PATH = "train_finetune_universat_activefire_semisupervised.py"
shutil.copy(PATH, PATH + ".bak")

with open(PATH, "r", encoding="utf-8") as f:
    content = f.read()

original = content

def replace_once(content, old, new, label):
    n = content.count(old)
    if n != 1:
        print(f"[FAIL] {label}: expected 1 occurrence, found {n}")
        sys.exit(1)
    return content.replace(old, new, 1)

# ---------------------------------------------------------------------------
# 1) Dataset class
# ---------------------------------------------------------------------------
OLD_DATASET = '''class ActiveFireUniverSatDataset(Dataset):
    """Load FLOGA .pt tensors listed in a CSV with labels, formatted for UniverSat.

    Output dict per sample:
        {
            "s2":        [1, 10, H, W]  (T=1, 10 S2 channels, normalised)
            "s2_dates":  [1]            (placeholder day-of-year)
            "label":     scalar long
            "path":      str
        }
    """

    # Landsat (10ch: B1,B2,B3,B4,B5,B6,B7,B9,B10,B11) -> UniverSat "s2" 10 slot
    # [B2,B3,B4,B5,B6,B7,B8,B8a,B11,B12] per vicinanza di lunghezza d'onda.
    # Landsat non ha le red-edge (S2 B5/B6/B7): riempite con rosso(idx3)/NIR(idx4).
    FLOGA_TO_S2_BAND_MAP = (1, 2, 3, 3, 3, 4, 4, 4, 5, 6)

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        img_size: int,
        s2_mean: List[float],
        s2_std: List[float],
        placeholder_doy: int = 120,
        only_label: int | None = None,
    ) -> None:
        self.data_root = data_root
        self.img_size = img_size
        self.placeholder_doy = placeholder_doy
        self.samples: List[Tuple[str, str, int]] = []

        # Normalisation buffers, shaped [10,1,1] for broadcasting on [10,H,W]
        self.s2_mean = torch.tensor(s2_mean, dtype=torch.float32).view(-1, 1, 1)
        self.s2_std = torch.tensor(s2_std, dtype=torch.float32).view(-1, 1, 1)
        self.band_map = torch.tensor(self.FLOGA_TO_S2_BAND_MAP, dtype=torch.long)

        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            expected = {"sample_name", "folder", "label"}
            if not expected.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"CSV {csv_path} must include columns {sorted(expected)}; "
                    f"found {reader.fieldnames}"
                )
            for row in reader:
                label = int(row["label"])
                if only_label is not None and label != only_label:
                    continue
                self.samples.append((row["sample_name"], row["folder"], label))

        if not self.samples:
            raise ValueError(f"No samples found in {csv_path} after filtering.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        sample_name, folder, label = self.samples[index]
        path = self.data_root / folder / f"{sample_name}.tif"

        try:
            array = tifffile.imread(path).astype(np.float32)
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
            return self.__getitem__((index + 1) % len(self.samples))

        if array.ndim == 3 and array.shape[0] < array.shape[2]:
            array = np.moveaxis(array, 0, -1)
        tensor = torch.from_numpy(array).permute(2, 0, 1).float()  # [C, H, W]

        if tensor.ndim != 3 or tensor.shape[0] != 10:
            print(f"[WARN] Invalid shape for {path}: {tuple(tensor.shape)}")
            return self.__getitem__((index + 1) % len(self.samples))

        # Resize to img_size (bilinear), same as the extraction dataloader
        tensor = resize(
            tensor,
            size=[self.img_size, self.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        # (1a) Reorder + pad 9 -> 10 bands to UniverSat "s2" layout
        tensor = tensor[self.band_map]  # [10, H, W]

        # (1b) Normalise with S2 mean/std (UniverSat "s2" expects standardised SR)
        tensor = (tensor - self.s2_mean) / self.s2_std

        # (1c) Add time dimension T=1 and placeholder day-of-year
        s2 = tensor.unsqueeze(0)  # [1, 10, H, W]
        s2_dates = torch.tensor([self.placeholder_doy], dtype=torch.long)  # [1]

        return {
            "s2": s2,
            "s2_dates": s2_dates,
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(path),
        }'''

NEW_DATASET = '''class ActiveFireUniverSatDataset(Dataset):
    """Load ActiveFire .tif tiles listed in a CSV with labels, formatted for
    UniverSat's spectral-override ("ms") SNAPSHOT mode -- SAME convention as
    the frozen extraction dataloader (UniverSat/dataloader.py), NOT the old
    AnySat-style fixed 10-slot "s2" band map (real bands, real wavelengths,
    real GSD, no red-edge duplication, no FLOGA-scale normalisation).

    Output dict per sample:
        {
            <cfg.modality_key>: [C, H, W]  (n_input_bands real Landsat bands,
                                             scaled by cfg.pixel_scale)
            "label":     scalar long
            "path":      str
        }
    """

    def __init__(
        self,
        csv_path: Path,
        data_root: Path,
        cfg: "BackboneConfig",
        only_label: int | None = None,
    ) -> None:
        self.data_root = data_root
        self.cfg = cfg
        self.img_size = cfg.img_size
        self.n_input_bands = cfg.n_input_bands
        self.modality_key = cfg.modality_key
        self.pixel_scale = cfg.pixel_scale
        self.samples: List[Tuple[str, str, int]] = []

        with csv_path.open("r", newline="") as f:
            reader = csv.DictReader(f)
            expected = {"sample_name", "folder", "label"}
            if not expected.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"CSV {csv_path} must include columns {sorted(expected)}; "
                    f"found {reader.fieldnames}"
                )
            for row in reader:
                label = int(row["label"])
                if only_label is not None and label != only_label:
                    continue
                self.samples.append((row["sample_name"], row["folder"], label))

        if not self.samples:
            raise ValueError(f"No samples found in {csv_path} after filtering.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        sample_name, folder, label = self.samples[index]
        path = self.data_root / folder / f"{sample_name}.tif"

        try:
            array = tifffile.imread(path).astype(np.float32)
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
            return self.__getitem__((index + 1) % len(self.samples))

        if array.ndim == 3 and array.shape[0] < array.shape[2]:
            array = np.moveaxis(array, 0, -1)
        tensor = torch.from_numpy(array).permute(2, 0, 1).float()  # [C, H, W]

        if tensor.ndim != 3 or tensor.shape[0] < self.n_input_bands:
            print(f"[WARN] Invalid shape for {path}: {tuple(tensor.shape)}")
            return self.__getitem__((index + 1) % len(self.samples))

        # Resize to img_size (bilinear), same as the frozen extraction dataloader
        tensor = resize(
            tensor,
            size=[self.img_size, self.img_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        # Keep the first n_input_bands REAL bands as-is (drop trailing thermal),
        # same selection as UniverSat/dataloader.py's use_spectral_override
        # branch. NO band duplication into fake S2 slots, NO FLOGA-scale
        # normalisation -- just the DN->reflectance pixel_scale from config.
        tensor = tensor[: self.n_input_bands]
        tensor = tensor * self.pixel_scale

        return {
            self.modality_key: tensor,   # [C, H, W] snapshot, "ms"
            "label": torch.tensor(label, dtype=torch.long),
            "path": str(path),
        }'''

content = replace_once(content, OLD_DATASET, NEW_DATASET, "dataset class")

# ---------------------------------------------------------------------------
# 2) _build_batch_dev definition
# ---------------------------------------------------------------------------
OLD_BBD = '''def _build_batch_dev(batch: dict, device: torch.device) -> Dict[str, torch.Tensor]:
    """Move the UniverSat input tensors to device, dropping non-tensor keys."""
    return {
        "s2": batch["s2"].to(device, non_blocking=True),
        "s2_dates": batch["s2_dates"].to(device, non_blocking=True),
    }'''

NEW_BBD = '''def _build_batch_dev(batch: dict, device: torch.device, cfg: "BackboneConfig") -> Dict[str, torch.Tensor]:
    """Move the UniverSat input tensors to device, dropping non-tensor keys."""
    mod_key = cfg.modality_key
    out = {mod_key: batch[mod_key].to(device, non_blocking=True)}
    if not cfg.use_spectral_override:
        date_key = f"{mod_key}_dates"
        out[date_key] = batch[date_key].to(device, non_blocking=True)
    return out'''

content = replace_once(content, OLD_BBD, NEW_BBD, "_build_batch_dev def")

# ---------------------------------------------------------------------------
# 3) universat_forward_patch
# ---------------------------------------------------------------------------
OLD_FWD = '''def universat_forward_patch(
    encoder: torch.nn.Module,
    batch_dev: Dict[str, torch.Tensor],
    patch_size_m: int,
) -> torch.Tensor:
    """Run UniverSat and return a channel-FIRST patch map [B, C, H, W].

    Calls encoder.model.encode() DIRECTLY (not the wrapper forward, which is
    @torch.no_grad()) so gradients flow into the student's unfrozen params.

    The output grid side G is derived from the input size and patch size the
    same way config.__post_init__ does: G = H / (patch_size_m / 10). With
    img_size=128 and patch_size_m=160 -> G=8, i.e. an 8x8x768 map, matching
    the frozen extraction.
    """
    data = {"s2": batch_dev["s2"], "s2_dates": batch_dev["s2_dates"]}
    H = batch_dev["s2"].shape[-2]
    gsd = 10  # UniverSat 's2' native resolution (metres/pixel)
    G = max(1, H // (patch_size_m // gsd))

    feats, _ = encoder.model.encode(
        data, patch_size=patch_size_m, output_grid=G
    )  # (B, G*G, D), registers already stripped

    B, N, D = feats.shape
    if N != G * G:
        raise RuntimeError(
            f"UniverSat encode returned {N} tokens but output_grid={G} expects "
            f"{G * G}. Check patch_size_m / img_size."
        )
    feats = feats.reshape(B, G, G, D).permute(0, 3, 1, 2).contiguous()
    return feats  # [B, D, G, G]'''

NEW_FWD = '''def universat_forward_patch(
    encoder: torch.nn.Module,
    batch_dev: Dict[str, torch.Tensor],
    cfg: "BackboneConfig",
) -> torch.Tensor:
    """Run UniverSat and return a channel-FIRST patch map [B, C, H, W].

    Calls encoder.model.encode() DIRECTLY (not the wrapper forward, which is
    @torch.no_grad()) so gradients flow into the student's unfrozen params.

    Mirrors UniverSatWrapper.forward() in model.py: when cfg.use_spectral_override
    is True (ActiveFire "ms" modality, an UNREGISTERED key) we pass wavelengths/
    input_res/subpatches explicitly, exactly like the frozen extraction path --
    NOT the old fixed-"s2"-slot / GSD=10 assumption this function used before.
    """
    mod_key = cfg.modality_key
    G = cfg.output_grid["patch"]

    if cfg.use_spectral_override:
        data = {mod_key: batch_dev[mod_key]}
        encode_extra = dict(
            wavelengths={mod_key: list(cfg.wavelengths_um)},
            input_res={mod_key: cfg.input_res_m},
            subpatches={mod_key: 1},
        )
    else:
        date_key = f"{mod_key}_dates"
        data = {mod_key: batch_dev[mod_key], date_key: batch_dev[date_key]}
        encode_extra = {}

    feats, _ = encoder.model.encode(
        data, patch_size=cfg.patch_size_m, output_grid=G, **encode_extra
    )  # (B, G*G, D), registers already stripped

    B, N, D = feats.shape
    if N != G * G:
        raise RuntimeError(
            f"UniverSat encode returned {N} tokens but output_grid={G} expects "
            f"{G * G}. Check patch_size_m / img_size."
        )
    feats = feats.reshape(B, G, G, D).permute(0, 3, 1, 2).contiguous()
    return feats  # [B, D, G, G]'''

content = replace_once(content, OLD_FWD, NEW_FWD, "universat_forward_patch")

# ---------------------------------------------------------------------------
# 4) log_first_batch_shapes (full function)
# ---------------------------------------------------------------------------
OLD_LOGFB = '''def log_first_batch_shapes(
    loader: DataLoader, encoder: torch.nn.Module,
    device: torch.device, use_amp: bool, patch_size_m: int,
) -> None:
    encoder.eval()
    for batch in loader:
        batch_dev = _build_batch_dev(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            fmap = universat_forward_patch(encoder, batch_dev, patch_size_m)
        print(f"[INFO] First batch s2 shape: {tuple(batch['s2'].shape)}")
        print(f"[INFO] First batch patch feature map shape: {tuple(fmap.shape)}")
        break'''

NEW_LOGFB = '''def log_first_batch_shapes(
    loader: DataLoader, encoder: torch.nn.Module,
    device: torch.device, use_amp: bool, cfg: "BackboneConfig",
) -> None:
    encoder.eval()
    for batch in loader:
        batch_dev = _build_batch_dev(batch, device, cfg)
        with torch.cuda.amp.autocast(enabled=use_amp):
            fmap = universat_forward_patch(encoder, batch_dev, cfg)
        print(f"[INFO] First batch {cfg.modality_key} shape: {tuple(batch[cfg.modality_key].shape)}")
        print(f"[INFO] First batch patch feature map shape: {tuple(fmap.shape)}")
        break'''

content = replace_once(content, OLD_LOGFB, NEW_LOGFB, "log_first_batch_shapes")

# ---------------------------------------------------------------------------
# 5-8) Remaining function signatures (body call-sites fixed by global passes)
# ---------------------------------------------------------------------------
content = replace_once(
    content,
    '    use_amp: bool,\n    patch_size_m: int,\n) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:',
    '    use_amp: bool,\n    cfg: "BackboneConfig",\n) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:',
    "precompute_teacher_cache signature",
)

content = replace_once(
    content,
    '    anom_margin: float, patch_size_m: int,\n) -> None:',
    '    anom_margin: float, cfg: "BackboneConfig",\n) -> None:',
    "gradient_sanity_check signature",
)

content = replace_once(
    content,
    '    patch_size_m: int,\n    margin_only: bool = False,\n) -> float:',
    '    cfg: "BackboneConfig",\n    margin_only: bool = False,\n) -> float:',
    "train_one_epoch signature",
)

content = replace_once(
    content,
    '    use_amp: bool, patch_size_m: int, tau: float = 0.99, rho: float = 0.05,\n) -> Dict[str, float | List[List[int]]]:',
    '    use_amp: bool, cfg: "BackboneConfig", tau: float = 0.99, rho: float = 0.05,\n) -> Dict[str, float | List[List[int]]]:',
    "evaluate_subspacead signature",
)

# ---------------------------------------------------------------------------
# 9) margin_only inline sub-batch dict
# ---------------------------------------------------------------------------
OLD_SUB = '''            sub = {
                "s2": batch["s2"][anom_post_mask_cpu].to(device, non_blocking=True),
                "s2_dates": batch["s2_dates"][anom_post_mask_cpu].to(device, non_blocking=True),
            }'''
NEW_SUB = '''            mod_key = cfg.modality_key
            sub_raw = {mod_key: batch[mod_key][anom_post_mask_cpu]}
            if not cfg.use_spectral_override:
                date_key = f"{mod_key}_dates"
                sub_raw[date_key] = batch[date_key][anom_post_mask_cpu]
            sub = _build_batch_dev(sub_raw, device, cfg)'''
content = replace_once(content, OLD_SUB, NEW_SUB, "margin_only sub-batch dict")

# ---------------------------------------------------------------------------
# 10) Global call-site fixes
# ---------------------------------------------------------------------------
n_bbd_calls = content.count("_build_batch_dev(batch, device)")
if n_bbd_calls != 4:
    print(f"[FAIL] expected 4 remaining _build_batch_dev(batch, device) calls, found {n_bbd_calls}")
    sys.exit(1)
content = content.replace("_build_batch_dev(batch, device)", "_build_batch_dev(batch, device, cfg)")

pattern = re.compile(r"universat_forward_patch\(([^,]+), ([^,]+), patch_size_m\)")
matches = pattern.findall(content)
if len(matches) != 5:
    print(f"[FAIL] expected 5 remaining universat_forward_patch(..., patch_size_m) calls, found {len(matches)}: {matches}")
    sys.exit(1)
content = pattern.sub(r"universat_forward_patch(\1, \2, cfg)", content)

n_kw = content.count("patch_size_m=patch_size_m,")
if n_kw != 5:
    print(f"[FAIL] expected 5 'patch_size_m=patch_size_m,' occurrences, found {n_kw}")
    sys.exit(1)
content = content.replace("patch_size_m=patch_size_m,", "cfg=config,")

content = replace_once(
    content,
    "log_first_batch_shapes(full_train_loader, student, device, use_amp, patch_size_m)",
    "log_first_batch_shapes(full_train_loader, student, device, use_amp, config)",
    "log_first_batch_shapes call",
)

# ---------------------------------------------------------------------------
# 11) run_training(): config/img_size/patch_size_m setup + dataset ctor calls
# ---------------------------------------------------------------------------
OLD_SETUP = '''    # S2 normalisation stats (custom or fallback)
    _af_cfg = build_config("activefire_pairs")
    s2_mean, s2_std = get_s2_norm_stats(
        args.s2_mean or _af_cfg.s2_mean, args.s2_std or _af_cfg.s2_std)

    img_size = args.img_size
    patch_size_m = args.patch_size_m

    # ---- Datasets ----
    full_train_dataset = ActiveFireUniverSatDataset(
        csv_path=train_csv, data_root=data_root, img_size=img_size,
        s2_mean=s2_mean, s2_std=s2_std, only_label=None,
    )
    val_dataset = ActiveFireUniverSatDataset(
        csv_path=val_csv, data_root=data_root, img_size=img_size,
        s2_mean=s2_mean, s2_std=s2_std, only_label=None,
    )'''

NEW_SETUP = '''    # UniverSat config (ActiveFire "ms" spectral-override preset) -- the SAME
    # config used by the frozen extraction (main.py): real wavelengths_um,
    # real input_res_m (GSD-corrected), pixel_scale, patch_size_m, output_grid.
    # This keeps fine-tuning input identical in convention to the fixed baseline.
    config = build_config("activefire_pairs")
    if args.img_size is not None:
        config.img_size = args.img_size
    if args.patch_size_m is not None:
        config.patch_size_m = args.patch_size_m
    img_size = config.img_size
    patch_size_m = config.patch_size_m

    # ---- Datasets ----
    full_train_dataset = ActiveFireUniverSatDataset(
        csv_path=train_csv, data_root=data_root, cfg=config, only_label=None,
    )
    val_dataset = ActiveFireUniverSatDataset(
        csv_path=val_csv, data_root=data_root, cfg=config, only_label=None,
    )'''

content = replace_once(content, OLD_SETUP, NEW_SETUP, "run_training setup block")

OLD_REBUILD = '''    # ---- (3) Teacher & student via from_pretrained (HuggingFace Hub) ----
    config = build_config("activefire_pairs")
    config.patch_size_m = patch_size_m
    config.img_size = img_size
    # We do explicit encode() forwards here, so the wrapper's extract_modes /
    # output_grid are irrelevant during fine-tuning.

    teacher = build_image_encoder(config)'''

NEW_REBUILD = '''    # ---- (3) Teacher & student via from_pretrained (HuggingFace Hub) ----
    # `config` already built above (img_size/patch_size_m already applied).
    # We do explicit encode() forwards here, so the wrapper's extract_modes /
    # output_grid are irrelevant during fine-tuning.

    teacher = build_image_encoder(config)'''

content = replace_once(content, OLD_REBUILD, NEW_REBUILD, "redundant config rebuild")

OLD_MARGIN_DS = '''        train_dataset = ActiveFireUniverSatDataset(
            csv_path=train_csv, data_root=data_root, img_size=img_size,
            s2_mean=s2_mean, s2_std=s2_std, only_label=1,
        )'''
NEW_MARGIN_DS = '''        train_dataset = ActiveFireUniverSatDataset(
            csv_path=train_csv, data_root=data_root, cfg=config, only_label=1,
        )'''
content = replace_once(content, OLD_MARGIN_DS, NEW_MARGIN_DS, "margin_only dataset ctor")

# ---------------------------------------------------------------------------
# 12) argparse defaults for patch-size-m / img-size
# ---------------------------------------------------------------------------
OLD_ARGS = '''    parser.add_argument("--patch-size-m", type=int, default=160,
                        help="UniverSat patch size in METRES (multiple of 10). "
                             "With img-size 128 @10m this gives an 8x8 patch grid, "
                             "matching the frozen extraction.")
    parser.add_argument("--img-size", type=int, default=128,
                        help="Spatial size (px) tiles are resized to (S2-native 10m).")'''

NEW_ARGS = '''    parser.add_argument("--patch-size-m", type=int, default=None,
                        help="UniverSat patch size in METRES. Default: taken from "
                             "config.py's activefire_pairs preset (960 m -- "
                             "geometrically consistent with the real ~60 m/pixel "
                             "GSD of resized ActiveFire tiles, giving an 8x8 patch "
                             "grid that matches the frozen extraction). Override "
                             "only if you know what you're doing.")
    parser.add_argument("--img-size", type=int, default=None,
                        help="Spatial size (px) tiles are resized to. Default: "
                             "taken from config.py's activefire_pairs preset (128).")'''

content = replace_once(content, OLD_ARGS, NEW_ARGS, "argparse defaults")

# ---------------------------------------------------------------------------
# Sanity: no leftover literal "patch_size_m" as a function PARAMETER/ARG token
# (some local variable usage of patch_size_m for logging is fine and expected)
# ---------------------------------------------------------------------------
leftover_calls = re.findall(r"universat_forward_patch\([^)]*patch_size_m[^)]*\)", content)
if leftover_calls:
    print(f"[FAIL] leftover universat_forward_patch(...patch_size_m...) calls: {leftover_calls}")
    sys.exit(1)

if content == original:
    print("[FAIL] content unchanged?!")
    sys.exit(1)

with open(PATH, "w", encoding="utf-8") as f:
    f.write(content)

print("[OK] patch applied successfully. Backup at", PATH + ".bak")
