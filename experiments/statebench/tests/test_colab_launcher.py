"""CPU-only unit tests for Google Colab v1beta LRO launcher (`colab_h100_launcher.py`)."""
from __future__ import annotations

import json
import os
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from experiments.statebench import colab_h100_launcher as cl
from experiments.statebench import train_statebench as ts


class _FakeResp:
    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self.text = json.dumps(payload) if isinstance(payload, (dict, list)) else str(payload or "")


class _FakeStateStore:
    def __init__(self) -> None:
        self.items: Dict[str, Any] = {}

    def add(self, session: Any) -> None:
        self.items[session.name] = session

    def get(self, name: str) -> Any:
        return self.items.get(name)

    def remove(self, name: str) -> None:
        self.items.pop(name, None)


def _sample_runtime(rt_id: str = "rt-abc", accel: str = "H100", shape: str = "SHAPE_STANDARD") -> Dict[str, Any]:
    return {
        "name": f"runtimes/{rt_id}",
        "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": accel, "shape": shape},
        "connectionInfo": {
            "endpoint": rt_id,
            "url": f"https://{rt_id}.example.invalid",
            "token": "tok-unit-test",
            "expireTime": "2030-01-01T00:00:00Z",
        },
    }


def test_no_hardcoded_project_ids_or_emails_in_launcher() -> None:
    src = Path(cl.__file__).read_text(encoding="utf-8")
    assert re.search(r"gen-lang-client-\d+", src) is None
    assert re.search(r"X-Goog-User-Project[\"']\s*:\s*[\"'][a-z0-9_-]+[\"']", src) is None
    assert re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", src) is None


def test_resolve_quota_project_strictly_from_flag_or_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COLAB_QUOTA_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_QUOTA_PROJECT", raising=False)
    assert cl.resolve_quota_project() is None
    monkeypatch.setenv("GOOGLE_CLOUD_QUOTA_PROJECT", "proj-gcp")
    assert cl.resolve_quota_project() == "proj-gcp"
    monkeypatch.setenv("COLAB_QUOTA_PROJECT", "proj-colab")
    assert cl.resolve_quota_project() == "proj-colab"
    assert cl.resolve_quota_project("proj-cli") == "proj-cli"


def test_gpu_policy_high_mem_and_fallback_validation() -> None:
    assert cl.resolve_high_mem("H100") is False
    assert cl.resolve_high_mem("G4") is False
    assert cl.resolve_high_mem("A100") is True
    assert cl.resolve_high_mem("A100", no_high_mem=True) is False
    assert cl.parse_gpu_fallback("H100", "H100,G4,A100,H100") == ["H100", "G4", "A100"]

    for bad in ("L4", "T4", "H100,L4", "A100,t4"):
        with pytest.raises(ValueError):
            cl.parse_gpu_fallback("H100", bad)


def test_v1beta_lro_wait_and_get_fallback_zero_retries() -> None:
    calls: List[Dict[str, Any]] = []
    rt = _sample_runtime("rt-h100", "H100", "SHAPE_STANDARD")

    def fake_req(method: str, url: str, **kwargs: Any) -> _FakeResp:
        calls.append({"method": method, "url": url, "headers": kwargs.get("headers"), "params": kwargs.get("params"), "json": kwargs.get("json")})
        if method == "POST" and url.endswith("/runtimes"):
            return _FakeResp(200, {"name": "operations/op-1", "done": False})
        if method == "POST" and url.endswith("/operations/op-1:wait"):
            return _FakeResp(405, {"error": {"message": "wait unsupported"}})
        if method == "GET" and url.endswith("/operations/op-1"):
            return _FakeResp(200, {"name": "operations/op-1", "done": True, "response": rt})
        raise AssertionError(f"Unexpected call: {method} {url}")

    client = cl.ColabV1BetaClient("test-proj", request_fn=fake_req, sleep_fn=lambda _: None)
    out = client.create_runtime("H100", high_mem=True)
    assert out["name"] == "runtimes/rt-h100"
    post_calls = [c for c in calls if c["method"] == "POST" and c["url"].endswith("/runtimes")]
    assert len(post_calls) == 1
    assert post_calls[0]["headers"]["X-Goog-User-Project"] == "test-proj"
    assert post_calls[0]["json"]["runtimeSpec"] == {
        "variant": "VARIANT_GPU",
        "accelerator": "H100",
        "shape": "SHAPE_STANDARD",
    }
    assert "requestId" in (post_calls[0]["params"] or {})


def test_v1beta_fallback_max_one_attempt_per_tier_and_blocks_l4() -> None:
    post_accels: List[str] = []

    def fake_req(method: str, url: str, **kwargs: Any) -> _FakeResp:
        if method == "POST" and url.endswith("/runtimes"):
            spec = kwargs["json"]["runtimeSpec"]
            post_accels.append(spec["accelerator"])
            if spec["accelerator"] == "H100":
                return _FakeResp(503, {"error": {"message": "capacity"}})
            return _FakeResp(200, {"name": "operations/op-g4", "done": False})
        if method == "POST" and url.endswith("/operations/op-g4:wait"):
            return _FakeResp(200, {"name": "operations/op-g4", "done": True, "response": _sample_runtime("rt-g4", "G4")})
        raise AssertionError(f"Unexpected call: {method} {url}")

    client = cl.ColabV1BetaClient("test-proj", request_fn=fake_req, sleep_fn=lambda _: None)
    # Rejects L4 BEFORE any POST!
    with pytest.raises(ValueError):
        client.create_runtime_with_fallback(["H100", "L4"])
    assert post_accels == []

    # H100 fails (1 attempt, zero retry) -> G4 succeeds (1 attempt) -> A100 not called
    gpu, shape, rt = client.create_runtime_with_fallback(["H100", "G4", "A100"])
    assert (gpu, shape, rt["name"]) == ("G4", "SHAPE_STANDARD", "runtimes/rt-g4")
    assert post_accels == ["H100", "G4"]


def test_execute_colab_run_v1beta_guaranteed_teardown_on_error(tmp_path: Path) -> None:
    deleted: List[str] = []
    active: Dict[str, Dict[str, Any]] = {}
    store = _FakeStateStore()

    def fake_req(method: str, url: str, **kwargs: Any) -> _FakeResp:
        if method == "GET" and url.endswith("/runtimes"):
            return _FakeResp(200, {"runtimes": list(active.values())})
        if method == "GET" and url.endswith("/runtimes/rt-err"):
            return _FakeResp(200, active["runtimes/rt-err"])
        if method == "POST" and url.endswith("/runtimes"):
            rt = _sample_runtime("rt-err", "H100")
            active[rt["name"]] = rt
            return _FakeResp(200, {"name": "operations/op-err", "done": True, "response": rt})
        if method == "DELETE":
            rname = "runtimes/" + url.rsplit("/", 1)[-1]
            deleted.append(rname)
            active.pop(rname, None)
            return _FakeResp(200, {})
        raise AssertionError(f"Unexpected call: {method} {url}")

    def failing_subproc(cmd: List[str], **kwargs: Any) -> Any:
        if "ssh" in cmd:
            assert store.get("sb-test") is not None
            raise RuntimeError("simulated ssh failure")
        return None

    client = cl.ColabV1BetaClient("test-proj", request_fn=fake_req, sleep_fn=lambda _: None)
    cmds = cl.build_remote_bootstrap_cmd(preset="phase2_v264_c2b_49M", run_name="unit_test_run")
    bundle = tmp_path / "code.tar.gz"
    bundle.write_bytes(b"fake")

    with pytest.raises(RuntimeError, match="simulated ssh failure"):
        cl.execute_colab_run(
            colab_cli=Path("colab"),
            session_name="sb-test",
            gpu_tiers=["H100", "G4"],
            no_high_mem=False,
            bundle_path=bundle,
            local_results_dir=tmp_path / "out",
            cmds=cmds,
            api_mode="v1beta",
            v1beta_client=client,
            subprocess_run=failing_subproc,
            store=store,
        )

    assert deleted == ["runtimes/rt-err"]
    assert active == {}
    assert store.get("sb-test") is None


def test_v264_presets_parse_cleanly_and_eval_snippet_compiles() -> None:
    parser = ts.build_arg_parser()
    for preset, seq_len in (("phase2_v264_c2b_49M", 4096), ("phase3_v264_c2b_49M", 6144)):
        cmds = cl.build_remote_bootstrap_cmd(preset=preset, run_name=f"test_{preset}")
        tcmd = cmds["train_cmd"]
        argv = shlex.split(tcmd[tcmd.index("train_statebench.py ") + len("train_statebench.py ") :])
        parsed = parser.parse_args(argv)
        assert parsed.banach_contraction is True
        assert parsed.no_dw_conv is True
        assert parsed.delta_gate_init == "long_overwrite"
        assert parsed.self_distill_teacher == "ema"
        assert abs(parsed.self_distill_weight - 0.12) < 1e-9
        assert abs(parsed.self_distill_anneal_start - 0.70) < 1e-9
        assert parsed.lr_gated_ema is True
        assert parsed.max_seq_len == seq_len
        assert (parsed.n_prelude_layers, parsed.n_core_layers, parsed.n_coda_layers) == (1, 6, 1)

        m = re.search(r'python3 -c "(.*)"; done;', cmds["eval_cmd"])
        assert m is not None
        compile(m.group(1), f"<eval_cmd:{preset}>", "exec")

    # P2 check: custom thinking_steps != 4 omits 4-element --t-sample-probs cleanly
    cmds_t8 = cl.build_remote_bootstrap_cmd(preset="phase2_v264_c2b_49M", run_name="test_t8", thinking_steps=8)
    assert "--t-sample-probs" not in cmds_t8["train_cmd"]
    argv_t8 = shlex.split(cmds_t8["train_cmd"][cmds_t8["train_cmd"].index("train_statebench.py ") + len("train_statebench.py ") :])
    parsed_t8 = parser.parse_args(argv_t8)
    assert parsed_t8.thinking_steps == 8


def test_execute_colab_run_v1beta_refreshes_proxy_token_before_each_stage_and_download(tmp_path: Path) -> None:
    store = _FakeStateStore()
    active: Dict[str, Dict[str, Any]] = {}
    token_counter = {"n": 0}
    seen_tokens_at_cmd: List[tuple[str, str]] = []
    deleted: List[str] = []

    def _fresh_rt() -> Dict[str, Any]:
        token_counter["n"] += 1
        rt = _sample_runtime("rt-long", "H100")
        rt["connectionInfo"]["token"] = f"tok-v{token_counter['n']}"
        return rt

    def fake_req(method: str, url: str, **kwargs: Any) -> _FakeResp:
        if method == "GET" and url.endswith("/runtimes"):
            return _FakeResp(200, {"runtimes": list(active.values())})
        if method == "GET" and url.endswith("/runtimes/rt-err"):
            return _FakeResp(200, active["runtimes/rt-err"])
        if method == "POST" and url.endswith("/runtimes"):
            rt = _fresh_rt()
            active[rt["name"]] = rt
            return _FakeResp(200, {"name": "operations/op-long", "done": True, "response": rt})
        if method == "GET" and url.endswith("/runtimes/rt-long"):
            # Simulate direct GET succeeding most calls, and returning 405 on call 3 to test list_runtimes() fallback!
            rt = _fresh_rt()
            active[rt["name"]] = rt
            if token_counter["n"] == 3:
                return _FakeResp(405, {"error": {"message": "use list fallback"}})
            return _FakeResp(200, rt)
        if method == "DELETE":
            rname = "runtimes/" + url.rsplit("/", 1)[-1]
            deleted.append(rname)
            active.pop(rname, None)
            return _FakeResp(200, {})
        raise AssertionError(f"Unexpected call: {method} {url}")

    def ok_subproc(cmd: List[str], **kwargs: Any) -> Any:
        s = store.get("sb-long")
        assert s is not None
        op = cmd[1] if len(cmd) > 1 else ""
        seen_tokens_at_cmd.append((op, s.token))
        return None

    client = cl.ColabV1BetaClient("test-proj", request_fn=fake_req, sleep_fn=lambda _: None)
    cmds = cl.build_remote_bootstrap_cmd(preset="phase2_v264_c2b_49M", run_name="long_run")
    bundle = tmp_path / "code.tar.gz"
    bundle.write_bytes(b"fake")

    res = cl.execute_colab_run(
        colab_cli=Path("colab"),
        session_name="sb-long",
        gpu_tiers=["H100"],
        no_high_mem=False,
        bundle_path=bundle,
        local_results_dir=tmp_path / "out",
        cmds=cmds,
        api_mode="v1beta",
        v1beta_client=client,
        subprocess_run=ok_subproc,
        store=store,
    )
    assert res["runtime_name"] == "runtimes/rt-long"
    # Upload got tok-v1; 4 ssh stages got refreshed tok-v2..tok-v5 (with tok-v3 via list fallback!); download got tok-v6!
    assert seen_tokens_at_cmd == [
        ("upload", "tok-v1"),
        ("ssh", "tok-v2"),
        ("ssh", "tok-v3"),
        ("ssh", "tok-v4"),
        ("ssh", "tok-v5"),
        ("download", "tok-v6"),
    ]
    assert deleted == ["runtimes/rt-long"]
    assert active == {}
    assert store.get("sb-long") is None
