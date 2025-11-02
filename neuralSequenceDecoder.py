import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from skimRNN import SkimRNN


@dataclass
class Sample:
    features: torch.Tensor
    feature_len: int
    targets: torch.Tensor
    target_len: int
    transcription: str


class TorchRecordDataset(Dataset):
    """
    Thin wrapper around the Torch record files produced by makeTorchRecordsFromSession.
    Each chunk_*.pt file is expected to contain a list of dictionaries with the keys
    created by convertToTorchRecord (input_features, seq_class_ids, etc.).
    """

    def __init__(
        self,
        chunk_dirs: Iterable[Path],
        limit: Optional[int] = None,
    ) -> None:
        self.samples: List[Sample] = []
        for chunk_dir in chunk_dirs:
            if not chunk_dir.exists():
                continue
            for chunk_path in sorted(chunk_dir.glob("*.pt")):
                chunk = torch.load(chunk_path)
                for raw in chunk:
                    features = raw["input_features"].to(dtype=torch.float32)
                    feature_len = int(raw["n_time_steps"].item())
                    seq = raw["seq_class_ids"].to(dtype=torch.long)
                    target_len = int(raw["n_seq_elements"].item())
                    transcription = raw.get("transcription_text", "")

                    if target_len == 0:
                        continue

                    self.samples.append(
                        Sample(
                            features=features,
                            feature_len=feature_len,
                            targets=seq[:target_len],
                            target_len=target_len,
                            transcription=transcription,
                        )
                    )
                    if limit is not None and len(self.samples) >= limit:
                        break
                if limit is not None and len(self.samples) >= limit:
                    break
        if not self.samples:
            raise RuntimeError(
                f"No samples found under {[str(p) for p in chunk_dirs]}"
            )

        self.feature_dim = self.samples[0].features.size(-1)
        self.vocab_size = (
            max(int(sample.targets.max().item()) for sample in self.samples) + 1
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]


def collate_torch_records(batch: List[Sample]) -> Dict[str, Any]:
    batch_size = len(batch)
    feature_dim = batch[0].features.size(-1)
    max_time = max(sample.feature_len for sample in batch)

    features = torch.zeros(batch_size, max_time, feature_dim, dtype=torch.float32)
    feature_lengths = torch.zeros(batch_size, dtype=torch.long)
    target_lengths = torch.zeros(batch_size, dtype=torch.long)
    targets_list: List[torch.Tensor] = []
    transcripts: List[str] = []

    for i, sample in enumerate(batch):
        time_len = sample.features.size(0)
        features[i, :time_len] = sample.features
        feature_lengths[i] = sample.feature_len
        targets_list.append(sample.targets)
        target_lengths[i] = sample.target_len
        transcripts.append(sample.transcription)

    targets = torch.cat(targets_list, dim=0)

    return {
        "features": features,
        "feature_lengths": feature_lengths,
        "targets": targets,
        "target_lengths": target_lengths,
        "targets_list": [t.tolist() for t in targets_list],
        "transcripts": transcripts,
    }


def _ensure_list(obj: Any, length: int) -> List[Any]:
    if isinstance(obj, (list, tuple)):
        return list(obj)
    return [obj for _ in range(length)]


def _to_dict(cfg: Any) -> Dict[str, Any]:
    if isinstance(cfg, dict):
        return cfg
    if cfg is None:
        return {}
    if isinstance(cfg, OmegaConf):
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[arg-type]
    return OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)  # type: ignore[arg-type]


class NeuralSequenceDecoder:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = _to_dict(cfg)
        self.mode = self.cfg.get("mode", "train")
        self.output_dir = Path(self.cfg.get("outputDir", "outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        seed = int(self.cfg.get("seed", 42))
        self._set_seed(seed)

        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(self.cfg.get("device", default_device))

        dataset_cfg = self.cfg.get("dataset", {})
        sessions = dataset_cfg.get("sessions", [])
        if not sessions:
            raise ValueError("dataset.sessions must be provided in the config.")

        data_dirs = _ensure_list(dataset_cfg.get("dataDir", []), len(sessions))
        if len(data_dirs) != len(sessions):
            raise ValueError("dataset.dataDir must have the same length as sessions.")

        train_split_name = dataset_cfg.get("trainSplit", "train")
        val_split_name = dataset_cfg.get("valSplit", "test")
        test_split_name = dataset_cfg.get("testSplit", "competitionHoldOut")

        self.datasets: Dict[str, TorchRecordDataset] = {}
        self.dataloaders: Dict[str, DataLoader] = {}

        def build_dirs(split_name: Optional[str]) -> List[Path]:
            if split_name is None:
                return []
            return [
                Path(root) / session / split_name
                for root, session in zip(data_dirs, sessions)
            ]

        train_dirs = build_dirs(train_split_name)
        val_dirs = build_dirs(val_split_name)
        test_dirs = build_dirs(test_split_name) if test_split_name else []

        if train_dirs:
            self.datasets["train"] = TorchRecordDataset(train_dirs)
        if val_dirs:
            try:
                self.datasets["val"] = TorchRecordDataset(val_dirs)
            except RuntimeError:
                pass
        if test_dirs:
            try:
                self.datasets["test"] = TorchRecordDataset(test_dirs)
            except RuntimeError:
                pass

        if not self.datasets:
            raise RuntimeError("No datasets could be loaded; check data paths.")

        reference_dataset = self.datasets.get(
            "train", next(iter(self.datasets.values()))
        )
        self.input_dim = reference_dataset.feature_dim
        self.n_classes = reference_dataset.vocab_size

        batch_size = int(self.cfg.get("batchSize", 8))
        num_workers = int(self.cfg.get("numWorkers", 0))

        for split, ds in self.datasets.items():
            shuffle = split == "train"
            self.dataloaders[split] = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=True,
                collate_fn=collate_torch_records,
            )

        self.model = self._build_model().to(self.device)
        self.criterion = nn.CTCLoss(blank=0, zero_infinity=True)
        self.optimizer = self._build_optimizer(self.model.parameters())
        self.scheduler = self._build_scheduler(self.optimizer)

        load_checkpoint = self.cfg.get("loadCheckpoint")
        if load_checkpoint is not None:
            self._load_checkpoint(Path(load_checkpoint))
        elif self.cfg.get("resume", False):
            resume_path = self.output_dir / "last.pt"
            if resume_path.exists():
                self._load_checkpoint(resume_path)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _build_model(self) -> nn.Module:
        model_cfg = self.cfg.get("model", {})

        large_hidden = int(model_cfg.get("largeCellSize", model_cfg.get("nUnits", 512)))
        small_hidden = int(
            model_cfg.get("smallCellSize", max(64, large_hidden // 2))
        )
        embed_dim = model_cfg.get("embedDim")
        num_layers = int(model_cfg.get("numLayers", model_cfg.get("nLayers", 2)))
        dropout = float(model_cfg.get("dropout", 0.1))
        tau = float(model_cfg.get("tau", 1.0))
        gate_hidden = int(model_cfg.get("gateHidden", 128))

        return SkimRNN(
            input_dim=self.input_dim,
            large_cell_size=large_hidden,
            small_cell_size=small_hidden,
            n_class=self.n_classes,
            embed_dim=embed_dim,
            num_layers=num_layers,
            dropout=dropout,
            tau=tau,
            gate_hidden=gate_hidden,
        )

    def _build_optimizer(self, params: Iterable[nn.Parameter]) -> optim.Optimizer:
        lr = float(self.cfg.get("learnRateStart", 1e-3))
        weight_decay = float(self.cfg.get("weightDecay", 0.0))
        betas = self.cfg.get("adamBetas", [0.9, 0.999])
        eps = float(self.cfg.get("adamEps", 1e-8))
        return optim.AdamW(params, lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay)

    def _build_scheduler(self, optimizer: optim.Optimizer):
        sched_cfg = self.cfg.get("scheduler", {})
        if not sched_cfg:
            return None

        schedule_type = sched_cfg.get("type", "").lower()
        if schedule_type == "cosine":
            t_max = int(sched_cfg.get("tMax", self.cfg.get("nEpochs", 20)))
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=t_max, eta_min=float(sched_cfg.get("etaMin", 0.0))
            )
        if schedule_type == "onecycle":
            max_lr = float(sched_cfg.get("maxLR", self.cfg.get("learnRateStart", 1e-3)))
            total_steps = int(sched_cfg.get("totalSteps", 0))
            epochs = int(self.cfg.get("nEpochs", 20))
            steps_per_epoch = total_steps or len(self.dataloaders["train"])
            return optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=max_lr,
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
            )
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(self) -> None:
        if "train" not in self.dataloaders:
            raise RuntimeError("Training requested but no train dataset is available.")

        n_epochs = int(self.cfg.get("nEpochs", 20))
        grad_clip = float(self.cfg.get("gradClipValue", 1.0))
        best_val_loss = math.inf

        for epoch in range(1, n_epochs + 1):
            train_metrics = self._run_epoch("train", epoch, grad_clip)
            val_metrics = None
            if "val" in self.dataloaders:
                val_metrics = self._run_epoch("val", epoch, train_mode=False)

            if val_metrics:
                current_val_loss = val_metrics["loss"]
                is_best = current_val_loss < best_val_loss
                best_val_loss = min(best_val_loss, current_val_loss)
            else:
                is_best = True  # If no validation set, always keep last as best

            self._save_checkpoint(epoch, is_best=is_best)

            if self.scheduler is not None:
                self.scheduler.step()

            self._log_epoch(epoch, train_metrics, val_metrics)

    def infer(self, split: Optional[str] = None) -> Dict[str, float]:
        if split is None:
            split = "test" if "test" in self.dataloaders else "val"
        if split not in self.dataloaders:
            raise RuntimeError(f"No dataloader available for split '{split}'.")

        checkpoint_path = self.output_dir / "best.pt"
        if checkpoint_path.exists():
            self._load_checkpoint(checkpoint_path, strict=False)

        metrics = self._run_epoch(split, epoch=0, train_mode=False)
        self._log_eval(split, metrics)
        return metrics

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _run_epoch(
        self,
        split: str,
        epoch: int,
        grad_clip: float = 0.0,
        train_mode: bool = True,
    ) -> Dict[str, float]:
        loader = self.dataloaders[split]
        training = train_mode and split == "train"
        self.model.train(mode=training)

        total_loss = 0.0
        total_tokens = 0
        total_edit = 0
        total_target_units = 0
        gate_probs_accum = []

        for batch in loader:
            features = batch["features"].to(self.device)
            feature_lengths = batch["feature_lengths"].to(self.device)
            targets = batch["targets"].to(self.device)
            target_lengths = batch["target_lengths"].to(self.device)

            if training:
                self.optimizer.zero_grad()

            step_logits, _, gate_probs, _ = self.model(features, feature_lengths)
            log_probs = step_logits.log_softmax(dim=-1).transpose(0, 1)

            loss = self.criterion(
                log_probs,
                targets,
                feature_lengths.cpu(),
                target_lengths.cpu(),
            )

            if training:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()

            total_loss += loss.item() * targets.size(0)
            total_tokens += targets.size(0)
            gate_probs_accum.append(gate_probs.detach().cpu())

            predictions = self._greedy_decode(step_logits, feature_lengths)
            for pred, target in zip(predictions, batch["targets_list"]):
                total_edit += self._edit_distance(pred, target)
                total_target_units += max(len(target), 1)

        avg_loss = total_loss / max(total_tokens, 1)
        ser = total_edit / max(total_target_units, 1)
        gate_probs_mean = (
            torch.cat(gate_probs_accum, dim=0).mean(dim=0).tolist()
            if gate_probs_accum
            else [0.5, 0.5]
        )

        return {
            "epoch": epoch,
            "loss": avg_loss,
            "seq_error_rate": ser,
            "gate_large_prob": gate_probs_mean[0],
            "gate_small_prob": gate_probs_mean[1],
        }

    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        state = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": self.cfg,
        }

        last_path = self.output_dir / "last.pt"
        torch.save(state, last_path)

        if is_best:
            best_path = self.output_dir / "best.pt"
            torch.save(state, best_path)

    def _load_checkpoint(self, checkpoint_path: Path, strict: bool = True) -> None:
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "best.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state["model_state"], strict=strict)
        if "optimizer_state" in state and self.mode == "train":
            self.optimizer.load_state_dict(state["optimizer_state"])

    # ------------------------------------------------------------------
    # Utility functions
    # ------------------------------------------------------------------
    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _greedy_decode(
        self, step_logits: torch.Tensor, lengths: torch.Tensor
    ) -> List[List[int]]:
        probs = step_logits.softmax(dim=-1)
        decoded: List[List[int]] = []
        for seq_probs, seq_len in zip(probs, lengths.tolist()):
            best = torch.argmax(seq_probs[:seq_len], dim=-1).tolist()
            collapsed: List[int] = []
            prev = None
            for token in best:
                if token != prev and token != 0:
                    collapsed.append(int(token))
                prev = token
            decoded.append(collapsed)
        return decoded

    def _edit_distance(self, pred: List[int], target: List[int]) -> int:
        m, n = len(pred), len(target)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if pred[i - 1] == target[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost,
                )
        return dp[m][n]

    def _log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]],
    ) -> None:
        msg = (
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_SER={train_metrics['seq_error_rate']:.4f} "
            f"gate=(large:{train_metrics['gate_large_prob']:.2f}, "
            f"small:{train_metrics['gate_small_prob']:.2f})"
        )
        if val_metrics:
            msg += (
                f" | val_loss={val_metrics['loss']:.4f} "
                f"val_SER={val_metrics['seq_error_rate']:.4f} "
                f"gate=(large:{val_metrics['gate_large_prob']:.2f}, "
                f"small:{val_metrics['gate_small_prob']:.2f})"
            )
        print(msg)

    def _log_eval(self, split: str, metrics: Dict[str, float]) -> None:
        print(
            f"[Eval:{split}] loss={metrics['loss']:.4f} "
            f"SER={metrics['seq_error_rate']:.4f} "
            f"gate=(large:{metrics['gate_large_prob']:.2f}, "
            f"small:{metrics['gate_small_prob']:.2f})"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PyTorch Skim-RNN speech sequence decoder."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML/JSON config file.",
    )
    parser.add_argument(
        "--mode",
        choices=["train", "infer"],
        help="Override mode defined in the config.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split to evaluate when running in infer mode.",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> Dict[str, Any]:
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    if args.mode:
        cfg["mode"] = args.mode

    decoder = NeuralSequenceDecoder(cfg)
    if decoder.mode == "train":
        decoder.train()
    else:
        decoder.infer(split=args.split)


if __name__ == "__main__":
    main()
