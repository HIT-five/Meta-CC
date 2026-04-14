"""
End-to-end example: conversation RL with Tinker + OpenClaw + Skills.

Run:
    python examples/run_conversation_rl.py

Prerequisites:
  - Tinker API key configured in ~/.metaclaw/config.yaml (rl.tinker_api_key / rl.api_key),
    or set TINKER_API_KEY env var manually.
  - PRM inference service (if use_prm=True; set use_prm=False to skip)
  - For skill evolution: AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT set

Data collection (two modes):

  1. Passive mode (openclaw_env_data_dir="", consistent with OpenClaw-RL):
     Configure OpenClaw to use the proxy (run openclaw_model_qwen.sh),
     then use OpenClaw normally.  The proxy collects training data automatically.

  2. Programmatic mode (openclaw_env_data_dir set):
     Provide a JSONL file at <openclaw_env_data_dir>/<split>.jsonl.
     Each line: {"task_id": "...", "instruction": "..."}
     A Qwen3-native agent loop drives tasks automatically via subprocess.
"""

import asyncio
import logging
import sys
import os
from pathlib import Path

# Make sure SkillRL root is importable when running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from metaclaw.config import MetaClawConfig
from metaclaw.config_store import ConfigStore
from metaclaw.trainer import MetaClawTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)


def _load_runtime_config() -> MetaClawConfig:
    """Load training/runtime config from ~/.metaclaw/config.yaml by default.

    You can override config path with:
      METACLAW_CONFIG=/abs/path/to/config.yaml
    """
    custom_path = os.environ.get("METACLAW_CONFIG", "").strip()
    if custom_path:
        store = ConfigStore(config_file=Path(custom_path).expanduser())
    else:
        store = ConfigStore()

    cfg = store.to_metaclaw_config()
    raw = store.load()
    rl = raw.get("rl", {}) if isinstance(raw, dict) else {}

    # Keep compatibility with examples/trainer.py that instantiate tinker directly.
    tinker_key = (rl.get("api_key") or rl.get("tinker_api_key") or "").strip()
    if tinker_key:
        os.environ.setdefault("TINKER_API_KEY", tinker_key)

    return cfg


async def main():
    config = _load_runtime_config()

    # Optional fallback for this example:
    # if examples/train.jsonl exists and no rollout dir is configured, enable it.
    if not config.openclaw_env_data_dir:
        train_jsonl = Path(__file__).resolve().parent / "train_part.jsonl"
        if train_jsonl.exists():
            config.openclaw_env_data_dir = str(train_jsonl.parent)
            config.openclaw_env_split = "train_part"

    trainer = MetaClawTrainer(config)
    await trainer.run()


if __name__ == "__main__":
    asyncio.run(main())
