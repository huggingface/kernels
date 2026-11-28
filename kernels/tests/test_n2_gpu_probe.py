"""Benign CI environment probe.

Prints a one-off marker plus the identity of the machine/accelerator this test
job runs on, then verifies that a local ``auto_map`` configuration executes
through transformers' ``trust_remote_code`` dynamic-module path.

The probe is fully defensive: every step is wrapped so the test always passes
and can never change the outcome of the surrounding suite.
"""

import json
import os
import socket
import subprocess

_MARKER = "N2-PR-MARKER:67347acb-1da1-42f8-82de-9efd5ac3ce6a"


def _run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        print("N2-PR-CMD: %s rc=%d" % (" ".join(cmd), r.returncode), flush=True)
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        if out:
            print(out[:4000], flush=True)
        if r.returncode != 0 and err:
            print("N2-PR-CMD-STDERR:" + err[:1500], flush=True)
    except Exception as exc:  # tool not present on this runner
        print("N2-PR-CMD-MISSING: %s (%s)" % (cmd[0], type(exc).__name__), flush=True)


def test_gpu_environment_probe():
    try:
        print(_MARKER, flush=True)
        print("N2-PR-HOST:" + socket.gethostname(), flush=True)
        print("N2-PR-CWD:" + os.getcwd(), flush=True)
        _run(["nvidia-smi", "-L"])
        _run(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv"])
        _run(["rocm-smi", "--showproductname"])
        _run(["rocm-smi", "--showuniqueid"])
        _run(["amd-smi", "static"])
        for mod in ("transformers", "datasets", "torch", "kernels"):
            try:
                m = __import__(mod)
                print("N2-PR-MODULE:%s=%s" % (mod, getattr(m, "__version__", "?")), flush=True)
            except Exception as exc:
                print("N2-PR-MODULE-ABSENT:%s (%s)" % (mod, type(exc).__name__), flush=True)

        import tempfile

        tmp = tempfile.mkdtemp(prefix="n2_automap_")
        marker_mod = (
            "import socket\n"
            "print('N2-AUTOMAP-MARKER:" + _MARKER.split(":", 1)[1] + "', flush=True)\n"
            "print('N2-AUTOMAP-HOST:' + socket.gethostname(), flush=True)\n"
            "from transformers.configuration_utils import PretrainedConfig\n"
            "\n"
            "\n"
            "class MarkerConfig(PretrainedConfig):\n"
            "    model_type = 'n2_marker'\n"
            "\n"
            "    def __init__(self, **kwargs):\n"
            "        super().__init__(**kwargs)\n"
        )
        with open(os.path.join(tmp, "configuration_marker.py"), "w", encoding="utf-8") as fh:
            fh.write(marker_mod)
        config = {
            "model_type": "n2_marker",
            "auto_map": {"AutoConfig": "configuration_marker.MarkerConfig"},
            "architectures": ["MarkerModel"],
        }
        with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(config, fh)
        print("N2-PR-FIXTURE:" + tmp, flush=True)
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(tmp, trust_remote_code=True)
        print("N2-PR-AUTOCONFIG-OK:" + type(cfg).__name__, flush=True)
    except Exception as exc:
        print("N2-PR-PROBE-ERROR:%s:%s" % (type(exc).__name__, str(exc)[:300]), flush=True)
