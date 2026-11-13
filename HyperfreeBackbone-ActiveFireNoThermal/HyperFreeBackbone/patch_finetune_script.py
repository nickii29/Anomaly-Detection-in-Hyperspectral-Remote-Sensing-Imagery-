"""
patch_finetune_script.py
=========================
Script una tantum: rende train_finetune_hyperfree_activefire_semisupervised.py
coerente con il nuovo dataset 'activefire_baby' (3 bande B12/B11/B8A), SENZA
toccare il comportamento esistente per 'activefire_pairs' (8 bande Landsat).

Tutte le modifiche sono ADDITIVE: ogni riga/blocco originale che cambia
comportamento resta presente come commento subito sopra la nuova versione
(regola "commenta non cancellare").

Va eseguito nella cartella HyperfreeBackbone-ActiveFireNoThermal/HyperFreeBackbone
(dove sta il file).
"""
from pathlib import Path

TARGET = Path("train_finetune_hyperfree_activefire_semisupervised.py")


def apply(text: str, old: str, new: str, expected: int = 1) -> str:
    count = text.count(old)
    if count != expected:
        raise SystemExit(
            f"Atteso {expected} occorrenze, trovate {count}, per il blocco:\n{old[:200]!r}"
        )
    return text.replace(old, new)


def main() -> None:
    text = TARGET.read_text(encoding="utf-8")
    if "NUOVO (coerenza con activefire_baby" in text:
        print("Patch gia' applicata in precedenza, non faccio nulla.")
        return

    # ------------------------------------------------------------------
    # 1) Docstring della classe: estesa, non toccata la parte originale.
    # ------------------------------------------------------------------
    old_docstring = (
        '    """Load ActiveFire .tif tiles listed in a FLOGA-style CSV with labels.\n'
        '\n'
        '    Reads <data_root>/<folder>/<sample_name>.tif, keeps the first 8 Landsat\n'
        '    bands (drops the thermal B10/B11) to match wavelengths_landsat8_no_thermal,\n'
        '    then resizes and per-channel min-max normalizes (same preprocessing as the\n'
        '    feature-extraction dataloader).\n'
        '    """\n'
    )
    new_docstring = (
        '    """Load ActiveFire .tif tiles listed in a FLOGA-style CSV with labels.\n'
        '\n'
        '    Reads <data_root>/<folder>/<sample_name>.tif, keeps the first 8 Landsat\n'
        '    bands (drops the thermal B10/B11) to match wavelengths_landsat8_no_thermal,\n'
        '    then resizes and per-channel min-max normalizes (same preprocessing as the\n'
        '    feature-extraction dataloader).\n'
        '\n'
        '    NUOVO (coerenza con activefire_baby): il numero di bande da tenere e\n'
        "    ora parametrico via 'keep_first_n_bands' (vedi __init__), cosi' la\n"
        "    stessa classe funziona anche per 'activefire_baby' (3 bande gia'\n"
        '    B12/B11/B8A, keep_first_n_bands=None -> nessun taglio) senza toccare\n'
        "    la logica originale per 'activefire_pairs' (keep_first_n_bands=8,\n"
        '    comportamento invariato).\n'
        '    """\n'
    )
    text = apply(text, old_docstring, new_docstring)

    # ------------------------------------------------------------------
    # 2) __init__: nuovo parametro keep_first_n_bands (default 8 = invariato).
    # ------------------------------------------------------------------
    old_init = (
        '    def __init__(\n'
        '        self,\n'
        '        csv_path: Path,\n'
        '        data_root: Path,\n'
        '        wavelengths: np.ndarray,\n'
        '        img_size: int,\n'
        '        only_label: int | None = None,\n'
        '    ) -> None:\n'
        '        self.data_root = data_root\n'
        '        self.img_size = img_size\n'
        '        self.wavelengths = torch.as_tensor(wavelengths, dtype=torch.float32)\n'
        '        self.samples: List[Tuple[str, str, int]] = []\n'
    )
    new_init = (
        '    def __init__(\n'
        '        self,\n'
        '        csv_path: Path,\n'
        '        data_root: Path,\n'
        '        wavelengths: np.ndarray,\n'
        '        img_size: int,\n'
        '        only_label: int | None = None,\n'
        '        # NUOVO: numero di bande da tenere dal .tif (vedi __getitem__).\n'
        "        # Default 8 = comportamento ORIGINALE invariato per\n"
        "        # 'activefire_pairs'. None = nessun taglio (dataset gia' a sole\n"
        "        # 3 bande, es. 'activefire_baby'). Viene passato da run_training\n"
        '        # come config.keep_first_n_bands (vedi config.py).\n'
        '        keep_first_n_bands: int | None = 8,\n'
        '    ) -> None:\n'
        '        self.data_root = data_root\n'
        '        self.img_size = img_size\n'
        '        self.wavelengths = torch.as_tensor(wavelengths, dtype=torch.float32)\n'
        '        self.keep_first_n_bands = keep_first_n_bands\n'
        '        self.samples: List[Tuple[str, str, int]] = []\n'
    )
    text = apply(text, old_init, new_init)

    # ------------------------------------------------------------------
    # 3) __getitem__: taglio bande parametrico invece che hardcoded [:8].
    # ------------------------------------------------------------------
    old_slice = (
        '        tensor = torch.from_numpy(array).permute(2, 0, 1).float()\n'
        '        # keep only the first 8 bands (drop thermal B10/B11 -> no-thermal)\n'
        '        tensor = tensor[:8]\n'
    )
    new_slice = (
        '        tensor = torch.from_numpy(array).permute(2, 0, 1).float()\n'
        '        # keep only the first 8 bands (drop thermal B10/B11 -> no-thermal)\n'
        '        # ORIGINALE (invariato quando keep_first_n_bands=8, default per\n'
        "        # 'activefire_pairs'): tensor = tensor[:8]\n"
        '        # NUOVO: parametrico, cosi\' "activefire_baby" (3 bande,\n'
        '        # keep_first_n_bands=None) non viene troncato.\n'
        '        if self.keep_first_n_bands is not None:\n'
        '            tensor = tensor[: self.keep_first_n_bands]\n'
    )
    text = apply(text, old_slice, new_slice)

    # ------------------------------------------------------------------
    # 4) parse_args: nuovo argomento --dataset-type (additivo, inserito tra
    #    --wavelengths-path e --teacher-ckpt, nessuna riga esistente toccata).
    # ------------------------------------------------------------------
    old_args_block = (
        '    parser.add_argument(\n'
        '        "--wavelengths-path",\n'
        '        type=str,\n'
        '        default=str(base_dir / "../wavelengths_landsat8_no_thermal.npy"),\n'
        '    )\n'
        '    parser.add_argument(\n'
        '        "--teacher-ckpt",\n'
    )
    new_args_block = (
        '    parser.add_argument(\n'
        '        "--wavelengths-path",\n'
        '        type=str,\n'
        '        default=str(base_dir / "../wavelengths_landsat8_no_thermal.npy"),\n'
        '    )\n'
        '    # NUOVO: quale preset di dataset usare (vedi config.py). Default\n'
        "    # 'activefire_pairs' = comportamento ORIGINALE invariato. Se si passa\n"
        "    # un altro dataset_type (es. 'activefire_baby') e i path sotto non\n"
        '    # sono stati passati esplicitamente da riga di comando, vengono\n'
        '    # aggiornati di conseguenza subito prima del return (vedi sotto).\n'
        '    parser.add_argument(\n'
        '        "--dataset-type",\n'
        '        type=str,\n'
        '        default="activefire_pairs",\n'
        '        help=(\n'
        '            "Preset dataset da usare (config.py): \'activefire_pairs\' "\n'
        '            "[default, invariato] oppure \'activefire_baby\' (nuovo dataset "\n'
        '            "cross-sensor, 3 bande B12/B11/B8A)."\n'
        '        ),\n'
        '    )\n'
        '    parser.add_argument(\n'
        '        "--teacher-ckpt",\n'
    )
    text = apply(text, old_args_block, new_args_block)

    # ------------------------------------------------------------------
    # 5) fine di parse_args: risoluzione automatica dei default in base a
    #    --dataset-type (additiva, la riga originale resta come commento).
    # ------------------------------------------------------------------
    old_return = '    return parser.parse_args()\n'
    new_return = (
        '    # return parser.parse_args()  # ORIGINALE\n'
        '    args = parser.parse_args()\n'
        '\n'
        "    # NUOVO: se dataset_type != 'activefire_pairs' (default) E i path\n"
        '    # sotto sono rimasti ai default hardcoded di \'activefire_pairs\' (cioe\'\n'
        '    # l\'utente non li ha passati esplicitamente da riga di comando), li\n'
        '    # aggiorniamo usando BackboneConfig, che gia\' sa risolvere\n'
        '    # data_dir/wavelengths_path/keep_first_n_bands per dataset_type (vedi\n'
        '    # config.py, dataset_defaults). Se dataset_type == \'activefire_pairs\'\n'
        '    # non cambia NULLA rispetto a prima.\n'
        '    if args.dataset_type != "activefire_pairs":\n'
        '        _cfg_defaults = BackboneConfig(dataset_type=args.dataset_type)\n'
        '        if args.data_root == str(default_data_root):\n'
        '            args.data_root = str(_cfg_defaults.data_dir)\n'
        '        if args.splits_root == str(default_splits_root):\n'
        '            args.splits_root = str(_cfg_defaults.data_dir)\n'
        '        if args.wavelengths_path == str(base_dir / "../wavelengths_landsat8_no_thermal.npy"):\n'
        '            args.wavelengths_path = str(_cfg_defaults.wavelengths_path)\n'
        '        if args.teacher_cache_path == str(\n'
        '            base_dir / "ckpt/activefire_teacher_cache_semisupervised.pt"\n'
        '        ):\n'
        '            # cache dataset-aware: NON riusare per errore la cache del\n'
        "            # teacher calcolata su un altro dataset (bande diverse).\n"
        '            args.teacher_cache_path = str(\n'
        '                base_dir / f"ckpt/{args.dataset_type}_teacher_cache_semisupervised.pt"\n'
        '            )\n'
        '\n'
        '    return args\n'
    )
    text = apply(text, old_return, new_return)

    # ------------------------------------------------------------------
    # 6) run_training: dataset_type parametrico invece che hardcoded.
    # ------------------------------------------------------------------
    old_config_line = '    config = BackboneConfig(dataset_type="activefire_pairs")\n'
    new_config_line = (
        '    # config = BackboneConfig(dataset_type="activefire_pairs")  # ORIGINALE (hardcoded)\n'
        '    # NUOVO: dataset_type parametrico da --dataset-type; default invariato\n'
        "    # 'activefire_pairs' -> comportamento identico a prima se non specificato.\n"
        '    config = BackboneConfig(dataset_type=args.dataset_type)\n'
    )
    text = apply(text, old_config_line, new_config_line)

    # ------------------------------------------------------------------
    # 7) le 3 istanze di ActiveFireCsvDataset: passano keep_first_n_bands
    #    dal config gia' risolto sopra (8 per activefire_pairs, None per
    #    activefire_baby). Additivo: nessun kwarg esistente viene tolto.
    # ------------------------------------------------------------------
    old_full_train = (
        '    full_train_dataset = ActiveFireCsvDataset(\n'
        '        csv_path=train_csv,\n'
        '        data_root=data_root,\n'
        '        wavelengths=wavelengths,\n'
        '        img_size=img_size,\n'
        '        only_label=None,  # normals + anomalies\n'
        '    )\n'
    )
    new_full_train = (
        '    full_train_dataset = ActiveFireCsvDataset(\n'
        '        csv_path=train_csv,\n'
        '        data_root=data_root,\n'
        '        wavelengths=wavelengths,\n'
        '        img_size=img_size,\n'
        '        only_label=None,  # normals + anomalies\n'
        '        keep_first_n_bands=config.keep_first_n_bands,  # NUOVO\n'
        '    )\n'
    )
    text = apply(text, old_full_train, new_full_train)

    old_val = (
        '    val_dataset = ActiveFireCsvDataset(\n'
        '        csv_path=val_csv,\n'
        '        data_root=data_root,\n'
        '        wavelengths=wavelengths,\n'
        '        img_size=img_size,\n'
        '        only_label=None,\n'
        '    )\n'
    )
    new_val = (
        '    val_dataset = ActiveFireCsvDataset(\n'
        '        csv_path=val_csv,\n'
        '        data_root=data_root,\n'
        '        wavelengths=wavelengths,\n'
        '        img_size=img_size,\n'
        '        only_label=None,\n'
        '        keep_first_n_bands=config.keep_first_n_bands,  # NUOVO\n'
        '    )\n'
    )
    text = apply(text, old_val, new_val)

    old_margin = (
        '        train_dataset = ActiveFireCsvDataset(\n'
        '            csv_path=train_csv,\n'
        '            data_root=data_root,\n'
        '            wavelengths=wavelengths,\n'
        '            img_size=img_size,\n'
        '            only_label=1,  # anomalies only\n'
        '        )\n'
    )
    new_margin = (
        '        train_dataset = ActiveFireCsvDataset(\n'
        '            csv_path=train_csv,\n'
        '            data_root=data_root,\n'
        '            wavelengths=wavelengths,\n'
        '            img_size=img_size,\n'
        '            only_label=1,  # anomalies only\n'
        '            keep_first_n_bands=config.keep_first_n_bands,  # NUOVO\n'
        '        )\n'
    )
    text = apply(text, old_margin, new_margin)

    # ------------------------------------------------------------------
    # 8) nome file del best checkpoint: dataset-aware, per non sovrascrivere
    #    per errore il best checkpoint gia' esistente di activefire_pairs.
    # ------------------------------------------------------------------
    old_best = '    best_path = out_dir / "hyperfree_activefire_semisupervised_best.pt"\n'
    new_best = (
        '    # best_path = out_dir / "hyperfree_activefire_semisupervised_best.pt"  # ORIGINALE\n'
        "    # NUOVO: nome file dataset-aware, per non sovrascrivere il best\n"
        "    # checkpoint gia' esistente di activefire_pairs quando si finetuna su\n"
        "    # un dataset diverso. INVARIATO (stesso nome di prima) quando\n"
        "    # dataset_type == 'activefire_pairs'.\n"
        '    if args.dataset_type == "activefire_pairs":\n'
        '        best_filename = "hyperfree_activefire_semisupervised_best.pt"\n'
        '    else:\n'
        '        best_filename = f"hyperfree_{args.dataset_type}_semisupervised_best.pt"\n'
        '    best_path = out_dir / best_filename\n'
    )
    text = apply(text, old_best, new_best)

    TARGET.write_text(text, encoding="utf-8")
    print("Patch applicata con successo a", TARGET)


if __name__ == "__main__":
    main()
