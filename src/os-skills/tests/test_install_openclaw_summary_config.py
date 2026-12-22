"""Validate copied model and gateway checks with a fake OpenClaw CLI."""

import contextlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

INSTALLER = (
    Path(__file__).resolve().parents[1] / "ai/install-openclaw/scripts/install_openclaw.py"
)


class OpenClawSummaryConfigTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("installer", INSTALLER)
        self.installer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.installer)

    @unittest.skipUnless(
        os.name == "posix" and Path("/bin/sh").is_file(), "POSIX shell required"
    )
    def simulate_check(self, config, inherited=""):
        with tempfile.TemporaryDirectory(prefix="claw-summary-") as tmp:
            root = Path(tmp)
            for directory in ("home", "bin", "tmp", "cache"):
                (root / directory).mkdir()
            fake = root / "bin" / "openclaw"
            fake.write_text(
                '#!/bin/sh\n[ "$*" = "models list" ] || exit 43\n'
                'printf "%s\\n" "${OPENCLAW_CONFIG_PATH:-DEFAULT}"\n',
                encoding="utf-8",
            )
            fake.chmod(0o755)
            env = {
                "HOME": str(root / "home"),
                "PATH": str(root / "bin"),
                "TMPDIR": str(root / "tmp"),
                "XDG_CACHE_HOME": str(root / "cache"),
            }
            if inherited:
                env["OPENCLAW_CONFIG_PATH"] = inherited
            flags = [] if config is None else ["--config", str(root / config)]
            metadata = {
                key: "synthetic" for key in (
                    "billing", "region", "provider_id", "api", "base_url",
                    "primary_model", "api_key_url", "model_catalog_url",
                )
            }
            output = io.StringIO()
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", [str(INSTALLER), *flags]),
                contextlib.redirect_stdout(output),
            ):
                args = self.installer.parse_args()
                self.installer.print_summary(metadata, args)
                expected = self.installer.openclaw_env(args, base={})["OPENCLAW_CONFIG_PATH"]
            command = next(
                line.strip() for line in output.getvalue().splitlines()
                if line.endswith("openclaw models list")
            )
            result = subprocess.run(
                ["/bin/sh", "-c", command], cwd=root, env=env,
                capture_output=True, text=True, check=True, timeout=6,
            )
            self.assertFalse(
                (root / config).exists() if config else (root / "home" / ".openclaw").exists()
            )
            return command, result.stdout.strip(), expected

    def test_custom_config_command_carries_the_selected_path(self):
        for config, inherited in (("my config.json", ""), ("Pat's config.json", "fallback.json")):
            with self.subTest(config=config):
                _, actual, expected = self.simulate_check(config, inherited)
                self.assertEqual(actual, expected)

    def test_default_config_does_not_inherit_different_override(self):
        _, actual, expected = self.simulate_check(None, "other config.json")
        self.assertEqual(actual, expected)

    def test_default_example_stays_plain(self):
        command, actual, _ = self.simulate_check(None)
        self.assertEqual(command, "openclaw models list")
        self.assertEqual(actual, "DEFAULT")

    def test_copied_checks_target_the_installed_gateway(self) -> None:
        shell = shutil.which("sh")
        if not shell:
            self.skipTest("POSIX shell required")
        config = str(Path("Pat's config.json").absolute())
        argv = [
            str(INSTALLER),
            "--config",
            config,
            "--api-key",
            "placeholder",
            "--dingtalk-client-id",
            "stub",
            "--dingtalk-client-secret",
            "stub",
        ]
        # The shell used to run the examples may differ from the installer's.
        stale = {
            "OPENCLAW_GATEWAY_PORT": "19138",
            "OPENCLAW_GATEWAY_URL": "ws://127.0.0.1:19139",
        }
        stub = (
            'openclaw() { printf "%s\\n" "$OPENCLAW_CONFIG_PATH" '
            '"$OPENCLAW_GATEWAY_PORT" "${OPENCLAW_GATEWAY_URL-unset}"; }'
        )
        inherited = [stale["OPENCLAW_GATEWAY_PORT"], stale["OPENCLAW_GATEWAY_URL"]]
        for flags, endpoint in (
            ([], ["18789", "unset"]),
            (["--gateway-port", "19137"], ["19137", "unset"]),
            (["--skip-gateway", "--gateway-port", "19137"], inherited),
        ):
            with self.subTest(flags=flags):
                output = io.StringIO()
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch.object(sys, "argv", argv + flags),
                    contextlib.redirect_stdout(output),
                ):
                    args = self.installer.parse_args()
                    _, metadata = self.installer.build_config(args)
                    self.installer.print_summary(metadata, args)
                lines = output.getvalue().splitlines()
                commands = []
                checks = (
                    "agent --message",
                    "gateway health",
                    "status",
                    "channels status",
                )
                for check in checks:
                    matches = [line for line in lines if f"openclaw {check}" in line]
                    self.assertEqual(len(matches), 1, check)
                    commands.extend(matches)
                # The final call sees the parent shell's original settings.
                result = subprocess.run(
                    [shell, "-ec", "\n".join([stub, *commands, "openclaw"])],
                    env={**stale, "OPENCLAW_CONFIG_PATH": "other.json"},
                    capture_output=True,
                    encoding="utf-8",
                    check=True,
                    timeout=6,
                )
                self.assertEqual(
                    result.stdout.splitlines(),
                    [config, *endpoint] * len(checks) + ["other.json", *inherited],
                )

    def test_summary_prints_trimmed_provider_and_primary_model(self):
        output = io.StringIO()
        argv = [str(INSTALLER), "--api-key", "sk-test-placeholder", "--skip-preflight",
                "--provider-id", "  custom-provider  ", "--model-id", "  custom-provider/ qwen3.6-plus  ",
                "--extra-model", "  bailian/ glm-5  "]
        with patch.object(sys, "argv", argv):
            args = self.installer.parse_args()
            _, metadata = self.installer.build_config(args)
            with contextlib.redirect_stdout(output):
                self.installer.print_summary(metadata, args)
        text = output.getvalue()
        self.assertIn("  provider: custom-provider\n", text)
        self.assertIn("  primary: custom-provider/qwen3.6-plus\n", text)


if __name__ == "__main__":
    unittest.main()
