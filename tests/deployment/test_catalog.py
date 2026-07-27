import json
from pathlib import Path

import pytest

from autococ.deployment.catalog import DeploymentCatalog
from autococ.deployment.models import Direction

ASSET_ROOT = Path(__file__).parents[2] / "assets"


def test_loads_each_supported_builtin_from_project_owned_defaults() -> None:
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    programs = [
        catalog.load_builtin(name, Direction.TOP_RIGHT)
        for name in ("dragon", "super_dragon", "electro_dragon")
    ]

    assert [program.name for program in programs] == [
        "dragon",
        "super_dragon",
        "electro_dragon",
    ]
    assert programs[2].actions[0].troop_name == "ballon.png"


def test_rejects_unknown_builtin_name() -> None:
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    with pytest.raises(ValueError, match="Unknown built-in"):
        catalog.load_builtin("smart", Direction.TOP_RIGHT)


def test_loads_a_custom_program_and_rejects_missing_template(tmp_path: Path) -> None:
    custom_path = tmp_path / "custom.json"
    custom_path.write_text(
        json.dumps(
            {
                "combos": [
                    {
                        "id": "safe",
                        "name": "Safe",
                        "actions": [
                            {
                                "type": "drop_troop",
                                "troop_name": "dragon.png",
                                "count": 1,
                                "coords": "@custom",
                                "custom_points": [[800, 450]],
                            }
                        ],
                    },
                    {
                        "id": "missing",
                        "name": "Missing",
                        "actions": [
                            {
                                "type": "drop_spell",
                                "spell_name": "not-project-owned.png",
                                "coords": "@custom",
                                "custom_points": [[800, 450]],
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    catalog = DeploymentCatalog(ASSET_ROOT / "defaults", ASSET_ROOT / "templates")

    program = catalog.load_custom(custom_path, "safe")

    assert program.name == "Safe"
    with pytest.raises(ValueError, match="Missing project-owned template"):
        catalog.load_custom(custom_path, "missing")
