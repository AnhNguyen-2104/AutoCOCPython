import os
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]
PACKAGED_TEMPLATE_FILES = {
    "attack_button.png",
    "battle_copter.png",
    "battle_copter_a.png",
    "battle_machine.png",
    "battle_machine_a.png",
    "end_battle.png",
    "find_match_n.png",
    "return_home_n.png",
    "start_attack_n.png",
    "switch_machine.png",
}


def test_built_wheel_contains_only_the_required_builder_runtime_assets(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    wheels = list(tmp_path.glob("*.whl"))
    assert len(wheels) == 1

    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())
        expected_templates = {
            f"autococ/assets/templates/{name}" for name in PACKAGED_TEMPLATE_FILES
        }
        expected_templates.update(
            f"autococ/assets/templates/digits/attack/{name}"
            for name in [*(f"{digit}.png" for digit in range(10)), "pt.png"]
        )
        assert expected_templates <= names
        assert "autococ/assets/models/deploy_zone.onnx" in names
        packaged_assets = {
            name for name in names if name.startswith("autococ/assets/")
        }
        assert not {
            name
            for name in packaged_assets
            if Path(name).suffix.lower() in {".dll", ".exe", ".pyd"}
        }
        wheel.extractall(tmp_path / "installed")

    packaged_root = tmp_path / "installed" / "autococ" / "assets"
    assert (packaged_root / "models" / "deploy_zone.onnx").is_file()
    unrelated = tmp_path / "unrelated-working-directory"
    unrelated.mkdir()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(tmp_path / "installed")
    startup = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
import sys

import autococ.__main__ as entry_point
from autococ.builder_base.assets import BuilderBaseAssetRegistry

installed = Path(sys.argv[1]).resolve()
module = Path(entry_point.__file__).resolve()
module.relative_to(installed)
assets = entry_point.resolve_builder_assets_dir()
assets.relative_to(installed)
BuilderBaseAssetRegistry(assets / "templates").validate()
assert callable(entry_point.build_builder_base_factory())
print(f"startup-ok module={module} assets={assets}")
""",
            str(tmp_path / "installed"),
        ],
        cwd=unrelated,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert startup.returncode == 0, startup.stdout + startup.stderr
    assert "startup-ok" in startup.stdout
