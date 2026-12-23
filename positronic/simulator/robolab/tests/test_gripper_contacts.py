"""The gripper sensors that ``gripper_contacts`` replaces, for fakes of RoboLab's env cfg and of its built scene."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from positronic.simulator.robolab import gripper_contacts

_OBJECTS = ['table', 'bin', 'lizard']


def _sensor_cfg(*names: str) -> Any:
    return SimpleNamespace(filter_prim_paths_expr=[f'/env/{name}' for name in names])


def _env_cfg(contact_gripper: dict[str, str | list[str]]) -> Any:
    """An env cfg with the sensors that RoboLab makes for ``_OBJECTS`` and the grippers of ``contact_gripper``."""
    sensors = {'bin__lizard': _sensor_cfg('lizard')}
    for label, target in contact_gripper.items():
        if isinstance(target, str):
            sensors[f'{label}__all_objs'] = _sensor_cfg('bin', 'lizard')
            sensors.update({f'{label}__{name}': _sensor_cfg(name) for name in _OBJECTS})
    return SimpleNamespace(
        contact_gripper=contact_gripper, contact_object_list=list(_OBJECTS), scene=SimpleNamespace(**sensors)
    )


def _built(env_cfg: Any, forces: dict[str, np.ndarray]) -> Any:
    """The scene of ``env_cfg`` once built: one sensor for each cfg that is left, with the ``forces`` by name."""
    return SimpleNamespace(
        sensors={
            name: SimpleNamespace(cfg=cfg, data=SimpleNamespace(force_matrix_w=forces.get(name)))
            for name, cfg in vars(env_cfg.scene).items()
        }
    )


_CLONES = 2


def _forces(columns: int) -> np.ndarray:
    return np.arange(_CLONES * columns * 3, dtype=float).reshape(_CLONES, 1, columns, 3)


def test_the_shared_sensor_the_table_and_the_object_pairs_stay():
    env_cfg = _env_cfg({'gripper': '/env/robot/hand'})

    gripper_contacts.remove_repeated(env_cfg)

    assert set(vars(env_cfg.scene)) == {'gripper__all_objs', 'gripper__table', 'bin__lizard'}


def test_each_removed_sensor_reads_the_forces_of_its_object():
    env_cfg = _env_cfg({'gripper': '/env/robot/hand'})
    columns = gripper_contacts.remove_repeated(env_cfg)
    forces = _forces(2)
    scene = _built(env_cfg, {'gripper__all_objs': forces})

    gripper_contacts.read_from_shared(scene, columns)

    np.testing.assert_array_equal(scene.sensors['gripper__bin'].data.force_matrix_w, forces[:, :, [0]])
    np.testing.assert_array_equal(scene.sensors['gripper__lizard'].data.force_matrix_w, forces[:, :, [1]])


def test_a_removed_sensor_follows_the_shared_sensor():
    env_cfg = _env_cfg({'gripper': '/env/robot/hand'})
    columns = gripper_contacts.remove_repeated(env_cfg)
    scene = _built(env_cfg, {'gripper__all_objs': _forces(2)})
    gripper_contacts.read_from_shared(scene, columns)

    scene.sensors['gripper__all_objs'].data = SimpleNamespace(force_matrix_w=_forces(2) + 100)

    np.testing.assert_array_equal(scene.sensors['gripper__bin'].data.force_matrix_w, _forces(2)[:, :, [0]] + 100)


def test_each_label_of_a_group_reads_its_own_shared_sensor():
    env_cfg = _env_cfg({'left': '/env/robot/left', 'right': '/env/robot/right', 'gripper': ['left', 'right']})
    columns = gripper_contacts.remove_repeated(env_cfg)
    scene = _built(env_cfg, {'left__all_objs': _forces(2), 'right__all_objs': _forces(2) + 100})

    gripper_contacts.read_from_shared(scene, columns)

    np.testing.assert_array_equal(scene.sensors['left__lizard'].data.force_matrix_w, _forces(2)[:, :, [1]])
    np.testing.assert_array_equal(scene.sensors['right__lizard'].data.force_matrix_w, _forces(2)[:, :, [1]] + 100)


def test_a_shared_sensor_with_another_number_of_columns_raises():
    env_cfg = _env_cfg({'gripper': '/env/robot/hand'})
    columns = gripper_contacts.remove_repeated(env_cfg)
    scene = _built(env_cfg, {'gripper__all_objs': _forces(3)})

    with pytest.raises(ValueError, match='3 columns for 2 objects'):
        gripper_contacts.read_from_shared(scene, columns)
