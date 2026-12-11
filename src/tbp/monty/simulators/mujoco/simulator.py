# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, Self, override

from mujoco import (
    MjData,
    MjModel,
    MjsBody,
    MjSpec,
    Renderer,
    mj_forward,
    mjtGeom,
    mjtLightType,
    mjtTexture,
    mjtTextureRole,
)

from tbp.monty.frameworks.actions.actions import Action
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.environments.environment import (
    ObjectID,
    ObjectInfo,
    SemanticID,
    SimulatedObjectEnvironment,
)
from tbp.monty.frameworks.models.abstract_monty_classes import Observations
from tbp.monty.frameworks.models.motor_system_state import ProprioceptiveState
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.geometry import Rotation
from tbp.monty.math import (
    IDENTITY_QUATERNION,
    ONES_VECTOR,
    ZERO_VECTOR,
    QuaternionWXYZ,
    VectorXYZ,
)
from tbp.monty.simulators.mujoco.agents import Agent
from tbp.monty.simulators.mujoco.objects import (
    ObjectMetadata,
    load_object_metadata,
)

if TYPE_CHECKING:
    from types import TracebackType

__all__ = [
    "DEFAULT_RESOLUTION",
    "PRIMITIVE_OBJECTS",
    "ActuateMethodMissing",
    "DataPathNotConfigured",
    "MissingObjectModel",
    "MissingObjectTexture",
    "MuJoCoSimulator",
    "UnknownObjectType",
]

logger = logging.getLogger(__name__)

HABITAT_SCALING_FACTOR = (0.1, 0.1, 0.1)
"""Scaling factor to make MuJoCo primitives roughly the same size
as their Habitat counterparts. This was determined by trial and error."""

PRIMITIVE_OBJECTS = {
    "box": mjtGeom.mjGEOM_BOX,
    "capsule": mjtGeom.mjGEOM_CAPSULE,
    "cylinder": mjtGeom.mjGEOM_CYLINDER,
    "ellipsoid": mjtGeom.mjGEOM_ELLIPSOID,
    "sphere": mjtGeom.mjGEOM_SPHERE,
}
"""Map of names to MuJoCo primitive object types"""

# TODO: remove once Habitat is gone and the test configs are updated to use
#   MuJoCo names for these objects.
HABITAT_PRIMITIVE_OBJECTS = {
    "capsule3DSolid": mjtGeom.mjGEOM_CAPSULE,
    "cubeSolid": mjtGeom.mjGEOM_BOX,
    "cylinderSolid": mjtGeom.mjGEOM_CYLINDER,
    # We're substituting a sphere for a cone because MuJoCo lacks a
    # cone primitive object as an option.
    "coneSolid": mjtGeom.mjGEOM_SPHERE,
}
"""Define primitives with the same names as Habitat uses so we don't
have to define new environment interface configurations during the
transition period."""

DEFAULT_RESOLUTION = Resolution2D(width=64, height=64)
"""Default rendering resolution in the event that there are no sensor
configurations, e.g. in tests."""

LoadedObjectKey = tuple[str, VectorXYZ]
"""Key for tracking what custom objects we've already loaded meshes for.
Includes scale since MuJoCo stores scale on the mesh, and not the geom."""


@dataclass
class ModelMetadata:
    """Dataclass to store custom object mesh and material names."""

    mesh_name: str
    material_name: str


class MuJoCoAgentFactory(Protocol):
    """Protocol for the partially applied Agent constructors from Hydra.

    This describes the parts of the callable Agent constructor and
    the `partial` type that we want to use.
    """

    def __call__(self, sim: MuJoCoSimulator) -> Agent: ...

    @property
    def keywords(self) -> dict[str, Any]:
        # The return type matches the type of the `partial.keywords` property.
        ...


class UnknownObjectType(RuntimeError):
    """An unknown object type is requested."""


class MissingObjectModel(RuntimeError):
    """An object type is missing an object model file."""


class MissingObjectTexture(RuntimeError):
    """An object type is missing a texture file."""


class DataPathNotConfigured(RuntimeError):
    """The simulator data_path is not configured and a custom object is requested."""


class ActuateMethodMissing(RuntimeError):
    """The simulator applied an action to an agent that lacks that actuate method."""

    agent_class: type
    method_name: str

    def __init__(self, agent_class: type, method_name: str) -> None:
        msg = f"{agent_class.__name__} does not understand '{method_name}'"
        super().__init__(msg)
        self.agent_class = agent_class
        self.method_name = method_name


class MuJoCoSimulator(SimulatedObjectEnvironment):
    """Simulator implementation for MuJoCo.

    MuJoCo's data model consists of three parts, a spec defining the scene, a
    model representing a scene generated from a spec, and the associated data or state
    of the simulation based on the model.

    To allow programmatic editing of the scene, we're using an MjSpec that we will
    recompile the model and data from whenever an object is added or removed.
    """

    spec: MjSpec
    model: MjModel
    data: MjData
    id_to_semantic_id: dict[ObjectID, SemanticID]
    """Mapping from internal object IDs to semantic IDs."""

    _data_path: Path | None
    """Path to load custom object assets from."""
    _raise_actuate_missing: bool
    """Whether calling a missing actuate method on a Agent should raise an exception."""
    _agent_partials: Sequence[MuJoCoAgentFactory]
    """Partially applied Agent constructors.
    These are expected to take a single argument, the simulator instance.
    """
    _agents: dict[AgentID, Agent]
    """Dictionary of AgentIDs to Agents"""
    _loaded_custom_types: dict[LoadedObjectKey, ModelMetadata]
    """Dictionary of custom loaded types, used to make sure we only add custom
    assets once."""
    _object_count: int
    """Count of the objects added the the scene, used for generating unique names."""
    _object_names: set[str]
    """A set of the object names added to the scene."""
    _renderers: dict[tuple[int, int], Renderer]
    """A dictionary cache of resolutions to Renderers."""

    def __init__(
        self,
        agents: Sequence[MuJoCoAgentFactory] | None = None,
        data_path: str | Path | None = None,
        raise_actuate_missing: bool = True,
    ) -> None:
        """Constructs a MuJoCo simulated environment.

        Args:
            agents: the agents to set up in the environment.
              These are provided by Hydra as partially applied constructors that
              are missing the `simulator` argument.
            data_path: the path to where custom object data should be loaded from.
            raise_actuate_missing: whether to raise an exception when an agent
              does not have an actuate method for an Action.
        """
        self._data_path = Path(data_path) if data_path else None
        self._raise_actuate_missing = raise_actuate_missing
        self._renderers = {}
        self._agent_partials = [] if agents is None else agents
        self._agents = {}

        self._object_count = 0
        self._object_names = set()
        self._loaded_custom_types = {}
        self.id_to_semantic_id = self._default_id_mapping()

        self.spec = MjSpec()
        self._configure_spec_settings()
        self._configure_lights()
        self._create_agents()
        self.model = self.spec.compile()
        self.data = MjData(self.model)
        self._configure_rendering()
        # Step the simulation so the agents are in their initial positions.
        mj_forward(self.model, self.data)

    def _recompile(self) -> None:
        """Recompile the MuJoCo model while retaining any state data."""
        self.model, self.data = self.spec.recompile(self.model, self.data)
        # The rendering has to be reconfigured and the renderers have to be
        # recreated when the model is updated.
        self._configure_rendering()
        self._close_renderers()
        # Step the simulation so any newly added objects are in their initial positions.
        mj_forward(self.model, self.data)

    def _configure_spec_settings(self) -> None:
        """Set all the relevant global settings on the spec object."""
        self.spec.option.gravity = (0.0, 0.0, 0.0)
        # Configure the maximum rendering resolution for the off-screen buffer.
        # Start with a default resolution in case we don't have agents and therefore
        # sensors to query, e.g. in tests.
        render_resolution = DEFAULT_RESOLUTION
        if self._agent_partials:
            render_resolution = self._max_sensor_resolution()
        g = self.spec.visual.global_
        g.offheight = render_resolution.height
        g.offwidth = render_resolution.width
        # Habitat used a znear and zfar of 0.01 and 1000.0 respectively. MuJoCo
        # lets us set these values directly, but it multiplies them by an `extent`
        # value, which defaults to 2.0. Trying to set this to 1.0 and then setting
        # the Z clipping values to match Habitat, we see a reduction in depth accuracy.
        # By leaving the `extent` alone and setting values that will result in matching
        # the Habitat values, we get better depth values, and avoid near clipping
        # issues we were getting with the default znear of `0.01`.
        self.spec.visual.map.znear = 0.005
        self.spec.visual.map.zfar = 500.0

    def _configure_rendering(self) -> None:
        # Disable shadow maps to speed up software rendering. We don't
        # need them with the YCB set, as the object textures already contain
        # shadows in the image.
        self.model.vis.quality.shadowsize = 0
        # Disable multi-sample antialiasing on the offscreen buffer.
        self.model.vis.quality.offsamples = 0

    def _configure_lights(self) -> None:
        """Configure the lights as needed.

        We're attempting to recreate the lighting setup we were getting from Habitat,
        i.e. a directional light from the front of the object, with ambient lighting
        on the back sides.

        Using a fixed ambient light on the back side doesn't provide good results, but
        putting it on the headlight does.

        Note: this makes a lot of assumptions about the layout of our scene and
          the objects in the scene.
        """
        # TODO: Consider making these configurable.

        # Configure the headlight to produce the ambient lighting we want on
        # the back of the objects.
        self.spec.visual.headlight.ambient = (0.5, 0.5, 0.5)
        self.spec.visual.headlight.diffuse = (0.0, 0.0, 0.0)
        self.spec.visual.headlight.specular = (0.0, 0.0, 0.0)
        # Add a directional light on the "front" side of the object.
        self.spec.worldbody.add_light(
            pos=(0, 0.0, 0.2),
            diffuse=(0.6, 0.6, 0.6),
            specular=(0.1, 0.1, 0.1),
            type=mjtLightType.mjLIGHT_DIRECTIONAL,
        )

    def renderer_for_res(self, resolution: Resolution2D) -> Renderer:
        """Creates or returns a renderer of the specified resolution.

        Used by Agents to get sensor specific renderers, since MuJoCo camera
        "resolution" doesn't affect the resolution of the captured images.

        Returns:
            a renderer of the specified resolution
        """
        resolution_key = (resolution.height, resolution.width)
        if resolution_key not in self._renderers:
            self._renderers[resolution_key] = Renderer(
                height=resolution.height, width=resolution.width, model=self.model
            )
        return self._renderers[resolution_key]

    def _create_agents(self) -> None:
        self._agents = {}
        for agent_partial in self._agent_partials:
            agent = agent_partial(self)
            self._agents[agent.id] = agent

    def _max_sensor_resolution(self) -> Resolution2D:
        """Returns the maximum width and heights of the sensors.

        Used by the simulator to determine the size of the off-screen rendering
        surface to ensure it is always large enough for any sensor images we
        need to render.

        Note: the maximum width and maximum height may come from separate sensors.

        Returns:
            max_width, max_height
        """
        max_width = max_height = 0
        # Introspect the agent partials to determine what the original sensor
        # configs were, so we can determine the maximum resolution needed.
        agent_sensor_cfgs: list[dict[SensorID, SensorConfig]] = [
            p.keywords["sensor_configs"] for p in self._agent_partials
        ]
        for sensor_cfgs in agent_sensor_cfgs:
            for sensor_cfg in sensor_cfgs.values():
                max_height = max(max_height, sensor_cfg.resolution.height)
                max_width = max(max_width, sensor_cfg.resolution.width)
        return Resolution2D(height=max_height, width=max_width)

    def remove_all_objects(self) -> None:
        """Removes all objects from the scene.

        Note: this does NOT reset the agents to their initial positions. Call
        `reset()` to do that.
        """
        for name in self._object_names:
            geom = self.spec.geom(name)
            self.spec.delete(geom)
        self._remove_assets()
        self.id_to_semantic_id = self._default_id_mapping()
        self._object_count = 0
        self._object_names = set()
        self._recompile()

    def _remove_assets(self) -> None:
        """Removes all meshes, materials, and textures for custom objects."""
        for mesh in self.spec.meshes:
            self.spec.delete(mesh)
        for material in self.spec.materials:
            self.spec.delete(material)
        for texture in self.spec.textures:
            self.spec.delete(texture)
        self._loaded_custom_types = {}

    @override
    def add_object(
        self,
        name: str,
        position: VectorXYZ = ZERO_VECTOR,
        rotation: QuaternionWXYZ = IDENTITY_QUATERNION,
        scale: VectorXYZ = ONES_VECTOR,
        semantic_id: SemanticID | None = None,
        primary_target_object: ObjectID | None = None,
    ) -> ObjectInfo:
        obj_name = f"{name}_{self._object_count}"

        if name in PRIMITIVE_OBJECTS:
            self._add_primitive_object(obj_name, name, position, rotation, scale)
        elif name in HABITAT_PRIMITIVE_OBJECTS:
            # Habitat primitive objects are much smaller than the default MuJoCo ones
            # so we need to adjust the default scale.
            scale = (
                scale[0] * HABITAT_SCALING_FACTOR[0],
                scale[1] * HABITAT_SCALING_FACTOR[1],
                scale[2] * HABITAT_SCALING_FACTOR[2],
            )
            self._add_primitive_object(obj_name, name, position, rotation, scale)
        else:
            self._add_custom_object(obj_name, name, position, rotation, scale)

        self._recompile()
        self._object_count += 1

        added_obj = self.model.geom(obj_name)
        # MuJoCo gives us NumPy arrays because `geom()` returns an accessor object
        # for the arrays in the model associated with the geom. We can assume `type`
        # always returns a single element array and just take the first element.
        # See https://mujoco.readthedocs.io/en/latest/python.html#named-access
        if semantic_id is None:
            semantic_id = SemanticID(added_obj.type[0])
        object_id = ObjectID(added_obj.id)
        self.id_to_semantic_id[object_id] = semantic_id
        self._object_names.add(obj_name)

        return ObjectInfo(
            object_id=object_id,
            semantic_id=semantic_id,
        )

    def _add_custom_object(
        self,
        obj_name: str,
        object_type: str,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        scale: VectorXYZ,
    ) -> None:
        """Adds a custom object loaded from the data_path to the scene.

        This assumes that each object's files are stored in a directory in the
        `data_path` matching the shape_type. It should contain the mesh in
        'textured.obj', the texture in 'texture_map.png', as well as a 'metadata.json'
        file with additional information we need to correctly add the object to
        the scene.

        Arguments:
            obj_name: Name for the object in the scene.
            object_type: Type of object to add, determines directory to look in.
            position: Initial position of the object.
            rotation: Initial orientation of the object.
            scale: Initial scale of the object.
        """
        object_key: LoadedObjectKey = (object_type, scale)
        if object_key not in self._loaded_custom_types:
            self._load_custom_object(object_key)

        metadata = self._loaded_custom_types[object_key]
        self.spec.worldbody.add_geom(
            name=obj_name,
            type=mjtGeom.mjGEOM_MESH,
            meshname=metadata.mesh_name,
            material=metadata.material_name,
            pos=position,
            quat=rotation,
        )

    def _load_custom_object(self, object_key: LoadedObjectKey) -> None:
        """Loads a custom object from the data_path into the spec.

        This should only be done once per custom object type.

        Raises:
            DataPathNotConfigured: if data_path is not configured
            UnknownObjectType: When the directory for the object_type is missing.
            MissingObjectTexture: When the texture map is missing.
            MissingObjectModel: When the object is missing.
        """
        object_type, scale = object_key

        if not self._data_path:
            raise DataPathNotConfigured(
                "Cannot load custom objects in simulator, "
                "'data_path' is not configured."
            )
        path = self._data_path / object_type
        texture_path = path / "texture_map.png"
        model_path = path / "textured.obj"

        metadata_path = path / "metadata.json"
        if metadata_path.exists():
            metadata = load_object_metadata(metadata_path, object_type)
        else:
            metadata = ObjectMetadata()

        obj_name_base = f"{object_type}_{scale[0]}_{scale[1]}_{scale[2]}"

        if not path.exists():
            raise UnknownObjectType(f"Unknown object type: {object_type}")
        if not texture_path.exists():
            raise MissingObjectTexture(
                f"The {object_type} is missing 'texture_map.png'."
            )
        if not model_path.exists():
            raise MissingObjectModel(f"The {object_type} is missing 'textured.obj'.")

        # MuJoCo doesn't seem to be able to load the referenced texture from the
        # 'texture.obj' file directly, so we have to load the texture separately and
        # create a material for it that we can add to the mesh.
        texture_name = f"{obj_name_base}_tex"
        self.spec.add_texture(
            name=texture_name,
            type=mjtTexture.mjTEXTURE_2D,
            file=str(texture_path),
        )

        material_name = f"{obj_name_base}_mat"
        mat = self.spec.add_material(
            name=material_name,
        )
        mat.textures[mjtTextureRole.mjTEXROLE_RGB] = texture_name

        actual_scale = (
            scale[0] * metadata.scale[0],
            scale[1] * metadata.scale[1],
            scale[2] * metadata.scale[2],
        )

        mesh_name = f"{obj_name_base}_mesh"
        self.spec.add_mesh(
            name=mesh_name,
            file=str(model_path),
            refquat=metadata.refquat,
            refpos=metadata.refpos,
            scale=actual_scale,
        )

        self._loaded_custom_types[object_key] = ModelMetadata(
            mesh_name=mesh_name,
            material_name=material_name,
        )

    def _add_primitive_object(
        self,
        obj_name: str,
        object_type: str,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        scale: VectorXYZ,
    ) -> None:
        """Adds a built-in MuJoCo primitive geom to the scene spec.

        Arguments:
            obj_name: Name for the object in the scene.
            object_type: The primitive object type to add.
            position: Initial position of the object.
            rotation: Initial orientation of the object.
            scale: Initial scale of the object.
        """
        # In Habitat, the capsule was initially oriented with the round portions at the
        # top and bottom along the vertical Y axis. MuJoCo places the capsule with the
        # round ends pointing towards and away from the agent along the Z axis.
        # To mimic Habitat's behaviour, we need to rotate the primitive object to
        # include that orientation change.
        habitat_correction_rot = Rotation.from_euler("x", -90, degrees=True)
        rotation_rot = Rotation.from_quat(rotation)
        rotation_rot = rotation_rot * habitat_correction_rot
        rotation_quat = rotation_rot.as_quat()

        world_body: MjsBody = self.spec.worldbody

        # TODO: remove try and except clauses when Habitat is removed
        try:
            geom_type = PRIMITIVE_OBJECTS[object_type]
        except KeyError:
            geom_type = HABITAT_PRIMITIVE_OBJECTS[object_type]

        if geom_type == mjtGeom.mjGEOM_CAPSULE:
            # Apply a scaling factor to the second scale parameter to match
            # Habitat's capsule dimensions. For the "capsule" geom, MuJoCo
            # only uses the first and second parts of scale to define the
            # radius of the end spheres and the half-length of the cylinder
            # portion in the middle.
            scale = (
                scale[0],
                scale[1] * 0.75,
                scale[2],
            )

        # TODO: should we encapsulate primitive objects into bodies?
        world_body.add_geom(
            name=obj_name,
            type=geom_type,
            size=scale,
            pos=position,
            quat=rotation_quat,
        )

    @property
    def observations(self) -> Observations:
        obs = Observations()
        for agent in self._agents.values():
            obs[agent.id] = agent.observations
        return obs

    @property
    def states(self) -> ProprioceptiveState:
        states = ProprioceptiveState()
        for agent in self._agents.values():
            states[agent.id] = agent.state
        return states

    @override
    def step(
        self, actions: Sequence[Action]
    ) -> tuple[Observations, ProprioceptiveState]:
        for action in actions:
            agent = self._agents[action.agent_id]
            logger.debug(f"Applying {action} to {agent}")
            try:
                action.act(agent)  # type: ignore[attr-defined]
            except AttributeError as exc:
                # Only catch missing actuate methods, propagate any other errors
                if exc.name and exc.name.startswith("actuate_"):
                    if self._raise_actuate_missing:
                        raise ActuateMethodMissing(
                            agent_class=exc.obj.__class__, method_name=exc.name
                        ) from None
                    msg = f"{exc.obj} does not understand {exc.name}"
                    logger.warning(msg)
                    continue
                raise
        mj_forward(self.model, self.data)
        return self.observations, self.states

    def reset(self) -> tuple[Observations, ProprioceptiveState]:
        for agent in self._agents.values():
            agent.reset()
        mj_forward(self.model, self.data)
        return self.observations, self.states

    def close(self) -> None:
        self._close_renderers()

    def _close_renderers(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        self.close()

    @staticmethod
    def _default_id_mapping() -> dict[ObjectID, SemanticID]:
        """Create the default ID mapping with an entry for the background.

        This is needed because the Habitat version would return 0 for the
        background, and MuJoCo sets the background to -1.

        Returns:
            new mapping dictionary
        """
        return {ObjectID(-1): SemanticID(0)}
