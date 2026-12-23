"""One contact sensor for each gripper label of a RoboLab scene, in place of one more for each object.

RoboLab makes a shared contact sensor of each gripper label against every contact object but the table, and one
sensor of the label against each object alone (``robolab.core.sensors.contact_sensor_utils.create_contact_sensors``).
The shared sensor has a column of forces for each object, which holds what the sensor of that object alone holds. A
check of RoboLab looks up the sensor of one object by its name, so each name stays and reads its column.

This module must work in RoboLab's isolated interpreter without Positronic installed.
"""

from types import SimpleNamespace
from typing import Any


def remove_repeated(env_cfg: Any) -> dict[str, tuple[str, int]]:
    """Take each gripper sensor of one object that the shared sensor of its label repeats out of the scene of
    ``env_cfg``, before the env is built. Return the name of the shared sensor and the column, by removed sensor."""
    scene = env_cfg.scene
    columns = {}
    for label, target in env_cfg.contact_gripper.items():
        if not isinstance(target, str):  # a group of labels has no sensor of its own
            continue
        shared = f'{label}__all_objs'
        shared_paths = getattr(scene, shared).filter_prim_paths_expr
        for name in dict.fromkeys(env_cfg.contact_object_list):
            sensor = f'{label}__{name}'
            (path,) = getattr(scene, sensor).filter_prim_paths_expr
            if path in shared_paths:
                columns[sensor] = (shared, shared_paths.index(path))
                delattr(scene, sensor)
    return columns


class _ObjectColumn:
    """The column of one object in a shared contact sensor, in the place of the contact sensor of that object.

    The scene updates and resets the shared sensor itself, so this one has nothing to do then.
    """

    supports_batch_update = False  # Isaac Lab 3 asks each sensor of a scene for this

    def __init__(self, shared: Any, column: int):
        self._shared = shared
        self._column = column
        self.cfg = shared.cfg  # RoboLab knows a contact sensor by the type of its cfg

    @property
    def data(self) -> Any:
        forces = self._shared.data.force_matrix_w
        forces = getattr(forces, 'torch', forces)  # Isaac Lab 3 wraps the tensor
        return SimpleNamespace(force_matrix_w=forces[:, :, self._column : self._column + 1])

    def update(self, dt: float, force_recompute: bool = False) -> None: ...

    def reset(self, env_ids: Any = None) -> None: ...


def read_from_shared(scene: Any, columns: dict[str, tuple[str, int]]) -> None:
    """Give each sensor name of ``columns``, from ``remove_repeated``, its column of a shared sensor of ``scene``."""
    for name, (shared_name, column) in columns.items():
        shared = scene.sensors[shared_name]
        found, asked = shared.data.force_matrix_w.shape[2], len(shared.cfg.filter_prim_paths_expr)
        if found != asked:
            raise ValueError(f'{shared_name} has {found} columns for {asked} objects, so no column is known')
        scene.sensors[name] = _ObjectColumn(shared, column)
