"""The compose files, the .env examples and the Dockerfile agree with each other and with the app. No Docker needed."""

import re
from pathlib import Path

import pytest
import yaml

from poly_chat import config

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def example(name):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))


def test_both_stacks_run_the_same_app():
    http, https = load("docker-compose.yml"), load("docker-compose.https.yml")
    a, b = http["services"]["app"], https["services"]["app"]
    assert a.pop("ports") == ["${PORT:-8000}:8000"] and b.pop("ports") == ["127.0.0.1:${PORT:-8000}:8000"]
    assert a == b and http["volumes"] == https["volumes"]


@pytest.mark.parametrize("compose, env", [("docker-compose.yml", ".env.example"), ("docker-compose.https.yml", ".env.https.example")])
def test_env_examples_list_every_setting(compose, env):
    text = "\n".join(line for line in (ROOT / compose).read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#"))
    used, listed = dict(re.findall(r"\$\{(\w+):-([^}]*)\}", text)), example(env)
    assert set(listed) == set(used) - {"NGINX_CONF"}
    assert {k: v for k, v in listed.items() if k != "TLS_SAN"}.items() <= used.items()


def test_settings_exist():
    """Every POLY_CHAT_ variable in the Docker files is one the app reads, and the defaults are the same."""
    known = set(re.findall(r"POLY_CHAT_\w+", Path(config.__file__).read_text(encoding="utf-8"))) | {"POLY_CHAT_SERVE_ARGS"}
    for name in ("Dockerfile", "docker-compose.yml", ".env.example"):
        assert set(re.findall(r"POLY_CHAT_\w+", (ROOT / name).read_text(encoding="utf-8"))) <= known | {"POLY_CHAT_"}, name
    defaults, env = config.Settings(), example(".env.example")
    assert env["POLY_CHAT_MODEL"] == defaults.model and int(env["POLY_CHAT_CONTEXT"]) == defaults.context
    assert env["POLY_CHAT_QUANTIZE"] == defaults.quantize
