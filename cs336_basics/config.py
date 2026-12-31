from dataclasses import dataclass, asdict
from pathlib import Path
import json

ROOT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class TrainConfig:
    # Model architecture
    vocab_size: int = 10000
    context_length: int = 256
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16
    d_ff: int = 1344
    rope_theta: float = 10000
    
    # Training hyperparameters
    batch_size: int = 32
    total_tokens: int = 327_680_000

    eval_batch_size: int = 32

    # Optimizer hyperparameters
    adam_betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    weight_decay: float = 0.1
    max_l2_norm: float = 1.0

    # Learning rate scheduling
    lr_min: float = 1e-4
    lr_max: float = 1e-3
    warmup_ratio: float = 0.05

    # Logging and checkpointing
    log_interval: int = 10
    eval_interval: int = 500
    eval_batches: int = 20
    checkpoint_interval: int = 1000
    output_dir: str = "checkpoints/baseline"
    resume_from: str | None = None

    # Runtime environment
    device: str = "cpu"
    seed: int = 42
    val_seed: int = 43

    data_dir: Path = ROOT_DIR / "data" / "encoded" / "tinystories_10k"

        
    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.context_length
    
    @property
    def num_steps(self) -> int:
        return self.total_tokens // self.tokens_per_step
    
    @property
    def warmup_steps(self) -> int:
        return int(self.num_steps * self.warmup_ratio)

    @classmethod
    def from_json(cls, config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        config["data_dir"] = Path(config["data_dir"])
        config["adam_betas"] = tuple(config["adam_betas"])

        return cls(**config)

    def save_json(self, config_path):
        config = asdict(self)
        config["data_dir"] = str(self.data_dir)

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
        