# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from functools import partial
from pathlib import Path
from unittest.mock import Mock

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import assume, given, settings
from mujoco import mjtGeom
from unittest_parametrize import ParametrizedTestCase, parametrize

from tbp.monty.frameworks.actions.actions import LookUp
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.sensors import Resolution2D
from tbp.monty.math import IDENTITY_QUATERNION, ZERO_VECTOR
from tbp.monty.simulators.mujoco.simulator import (
    DEFAULT_RESOLUTION,
    PRIMITIVE_OBJECTS,
    ActuateMethodMissing,
    DataPathNotConfigured,
    MissingObjectModel,
    MissingObjectTexture,
    MuJoCoSimulator,
    UnknownObjectType,
)

# Parameters for add primitive object tests
SHAPE_PARAMS = [(s, v) for s, v in PRIMITIVE_OBJECTS.items()]

AGENT_ID = AgentID("agent_id_0")

CUSTOM_OBJECT_DATA_PATH = (
    Path(__file__).parents[2] / "resources" / "test_custom_objects"
)


class MuJoCoSimulatorTestCase(ParametrizedTestCase):
    def test_initial_scene_is_empty(self) -> None:
        with MuJoCoSimulator() as sim:
            assert sim.model.ngeom == 0
            assert len(sim.spec.geoms) == 0

    @parametrize(
        "shape,shape_type",
        SHAPE_PARAMS,
    )
    def test_add_primitive_object(self, shape: str, shape_type: mjtGeom) -> None:
        with MuJoCoSimulator() as sim:
            sim.add_object(shape)

            assert sim.model.ngeom == 1
            assert len(sim.spec.geoms) == 1
            # 1. Check that the spec was updated
            geom = sim.spec.geom(f"{shape}_0")
            assert geom.type == shape_type
            assert geom.name == f"{shape}_0"

            # 2. Check that the model was updated
            # This raises if it doesn't exist
            sim.model.geom(f"{shape}_0")

    def test_multiple_objects_have_different_ids(self) -> None:
        """Test that multiple objects have different IDs.

        To prevent name collisions in the MuJoCo spec, the names of objects are
        suffixed with their "object number", an increasing index of the objects in the
        scene. So, several objects should be numbered in the order they were added.
        """
        shapes = ["box", "box", "box"]
        with MuJoCoSimulator() as sim:
            for shape in shapes:
                sim.add_object(shape)

            count = len(shapes)
            assert sim.model.ngeom == count
            assert len(sim.spec.geoms) == count
            for i, shape in enumerate(shapes):
                geom = sim.spec.geom(f"{shape}_{i}")
                assert geom is not None
                # Raises if geom doesn't exist with ID
                sim.model.geom(f"{shape}_{i}")

    def test_remove_all_objects(self) -> None:
        with MuJoCoSimulator() as sim:
            sim.add_object("box")
            sim.add_object("capsule")

            assert sim.model.ngeom == 2
            assert len(sim.spec.geoms) == 2
            assert sim.spec.geom("box_0") is not None
            assert sim.spec.geom("capsule_1") is not None

            sim.remove_all_objects()
            assert sim.model.ngeom == 0
            assert len(sim.spec.geoms) == 0
            assert sim.spec.geom("box_0") is None
            assert sim.spec.geom("capsule_1") is None

    def test_primitive_object_positioning(self) -> None:
        with MuJoCoSimulator() as sim:
            sim.add_object("box", position=(1.0, 1.0, 2.0))

            geom = sim.spec.geom("box_0")
            assert geom.type == mjtGeom.mjGEOM_BOX
            assert np.allclose(geom.pos, np.array([1.0, 1.0, 2.0]))

    def test_primitive_box_scaling(self) -> None:
        with MuJoCoSimulator() as sim:
            sim.add_object("box", scale=(3.0, 3.0, 3.0))

            geom = sim.spec.geom("box_0")
            assert geom.type == mjtGeom.mjGEOM_BOX
            assert np.allclose(geom.size, np.array([3.0, 3.0, 3.0]))

    def test_primitive_sphere_scaling(self) -> None:
        """Test that scaling works correctly on a sphere."""
        with MuJoCoSimulator() as sim:
            sim.add_object("sphere", scale=(3.0, 3.0, 3.0))

            assert np.allclose(
                sim.model.geom("sphere_0").size, np.array([3.0, 3.0, 3.0])
            )

    def test_custom_object_adding(self) -> None:
        """Test adding a custom object to the scene."""
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("valid_object")

            geom = sim.spec.geom("valid_object_0")
            assert geom.type == mjtGeom.mjGEOM_MESH

            mesh = sim.spec.mesh(geom.meshname)
            assert np.allclose(mesh.refpos, [1.0, 1.0, 1.0])
            assert np.allclose(
                mesh.refquat, [np.sin(np.pi / 4), np.cos(np.pi / 4), 0.0, 0.0]
            )

    def test_custom_object_scaling_in_call(self):
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("valid_object", scale=(2.0, 2.0, 2.0))

            geom = sim.spec.geom("valid_object_0")
            assert geom.type == mjtGeom.mjGEOM_MESH
            assert geom.meshname == "valid_object_2.0_2.0_2.0_mesh"

            mesh = sim.spec.mesh(geom.meshname)
            assert np.allclose(mesh.scale, [2.0, 2.0, 2.0])

    def test_custom_object_scaling_from_metadata(self) -> None:
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("scaled_object")

            geom = sim.spec.geom("scaled_object_0")
            assert geom.type == mjtGeom.mjGEOM_MESH
            # The mesh name scale values are relative to the requested scale
            # not the actual scale value used.
            assert geom.meshname == "scaled_object_1.0_1.0_1.0_mesh"

            mesh = sim.spec.mesh(geom.meshname)
            assert np.allclose(mesh.scale, [3.0, 3.0, 3.0])

    @given(
        scale_x=st.floats(min_value=0.0001, max_value=2.0),
        scale_y=st.floats(min_value=0.0001, max_value=2.0),
        scale_z=st.floats(min_value=0.0001, max_value=2.0),
    )
    @settings(deadline=1000)
    def test_custom_object_scaling_with_both(
        self, scale_x: float, scale_y: float, scale_z: float
    ) -> None:
        """Test scaling a custom object when a scale is defined in both places.

        We want to make sure that we use the scale argument to scale an object based
        on its default scale, so if that default scale isn't 1.0 then we need to make
        sure we scale that instead of just replacing it with the argument scale.
        """
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("scaled_object", scale=(scale_x, scale_y, scale_z))

            geom = sim.spec.geom("scaled_object_0")
            assert geom.type == mjtGeom.mjGEOM_MESH
            # The mesh name scale values are relative to the requested scale
            # not the actual scale value used.
            assert geom.meshname == f"scaled_object_{scale_x}_{scale_y}_{scale_z}_mesh"

            mesh = sim.spec.mesh(geom.meshname)
            assert np.allclose(
                mesh.scale,
                [
                    # 3.0 is the default scale of this object set in the metadata
                    scale_x * 3.0,
                    scale_y * 3.0,
                    scale_z * 3.0,
                ],
            )

    def test_duplicate_custom_objects_share_meshes(self) -> None:
        """Test adding multiple custom objects that share the same mesh.

        MuJoCoSimulator won't allow adding the same meshes, materials, or textures
        more than once. This test confirms that we can successfully add multiple
        objects that use the same mesh without trying to re-add the mesh, material,
        and texture.
        """
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("valid_object")
            sim.add_object("valid_object")

            geom0 = sim.spec.geom("valid_object_0")
            assert geom0.type == mjtGeom.mjGEOM_MESH

            geom1 = sim.spec.geom("valid_object_1")
            assert geom1.type == mjtGeom.mjGEOM_MESH

            mesh0 = sim.spec.mesh(geom0.meshname)
            mesh1 = sim.spec.mesh(geom1.meshname)
            assert mesh0 is mesh1

    def test_duplicate_custom_objects_different_scales(self) -> None:
        """Test adding multiple custom objects from the same source at two scale.

        Since MuJoCo stores scale in the mesh and not the geom, we need to have
        different meshes when the scale doesn't match. Thus, we can check that the
        two geoms have different meshes.
        """
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("valid_object")
            sim.add_object("valid_object", scale=(2.0, 2.0, 2.0))

            geom0 = sim.spec.geom("valid_object_0")
            assert geom0.type == mjtGeom.mjGEOM_MESH

            geom1 = sim.spec.geom("valid_object_1")
            assert geom1.type == mjtGeom.mjGEOM_MESH

            mesh0 = sim.spec.mesh(geom0.meshname)
            mesh1 = sim.spec.mesh(geom1.meshname)
            assert mesh0 is not mesh1

    def test_adding_custom_objects_after_removing_all(self):
        """Test adding a custom object after removing all objects.

        The current implementation of `remove_all_objects` works by creating
        a new empty MjSpec object and then adding back the agents, which invalidates
        all the existing objects, meshes, materials, and textures.

        This test confirms that trying to add a custom object after removing all
        objects works, and re-adds the mesh, material, and texture.
        """
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("valid_object")

            geom0 = sim.spec.geom("valid_object_0")
            assert geom0.type == mjtGeom.mjGEOM_MESH

            sim.remove_all_objects()
            assert sim.spec.geom("valid_object_0") is None

            sim.add_object("valid_object")
            geom0 = sim.spec.geom("valid_object_0")
            assert geom0.type == mjtGeom.mjGEOM_MESH
            assert sim.spec.mesh(geom0.meshname) is not None

    def test_custom_object_with_no_data_path(self):
        with (
            MuJoCoSimulator(data_path=None) as sim,
            pytest.raises(DataPathNotConfigured),
        ):
            sim.add_object("valid_object")

    def test_custom_object_missing(self) -> None:
        with (
            MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim,
            pytest.raises(UnknownObjectType),
        ):
            sim.add_object("invalid_object")

    def test_custom_object_missing_texture(self) -> None:
        with (
            MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim,
            pytest.raises(MissingObjectTexture),
        ):
            sim.add_object("missing_texture")

    def test_custom_object_missing_model(self) -> None:
        with (
            MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim,
            pytest.raises(MissingObjectModel),
        ):
            sim.add_object("missing_model")

    def test_custom_object_missing_metadata(self) -> None:
        with MuJoCoSimulator(data_path=CUSTOM_OBJECT_DATA_PATH) as sim:
            sim.add_object("missing_metadata")

            geom = sim.spec.geom("missing_metadata_0")
            assert geom.type == mjtGeom.mjGEOM_MESH

            mesh = sim.spec.mesh(geom.meshname)
            assert np.allclose(mesh.refpos, ZERO_VECTOR)
            assert np.allclose(mesh.refquat, IDENTITY_QUATERNION)

    def test_agent_that_does_not_understand_an_action(self) -> None:
        """Ensure the simulator works with an agent that doesn't respond to actions.

        When configured NOT to raise errors, we want to confirm that the simulator
        doesn't raise an exception when an agent lacks an actuate method.
        """
        agent_mock = Mock(id=AGENT_ID)
        agent_mock.max_sensor_resolution = DEFAULT_RESOLUTION
        # Mocks default to responding to everything, so we need to remove
        # the method name we want the agent to not respond to.
        del agent_mock.actuate_look_up
        AgentMockClass = Mock(return_value=agent_mock)  # noqa: N806
        action = LookUp(AGENT_ID, rotation_degrees=5.0)

        sim = MuJoCoSimulator(
            agents=[partial(AgentMockClass, sensor_configs={})],
            raise_actuate_missing=False,
        )
        with sim:
            sim.step([action])

    def test_agent_that_does_not_understand_an_action_raises(self) -> None:
        """Ensure the simulator raises with an agent that doesn't respond to actions.

        When configured to raise on errors, we want to confirm that the simulator
        raises the expected exception when an agent lacks an actuate method.
        """
        agent_mock = Mock(id=AGENT_ID)
        agent_mock.max_sensor_resolution = DEFAULT_RESOLUTION
        # Mocks default to responding to everything, so we need to remove
        # the method name we want the agent to not respond to.
        del agent_mock.actuate_look_up
        AgentMockClass = Mock(return_value=agent_mock)  # noqa: N806
        action = LookUp(AGENT_ID, rotation_degrees=5.0)

        sim = MuJoCoSimulator(
            agents=[partial(AgentMockClass, sensor_configs={})],
            raise_actuate_missing=True,
        )
        with sim, pytest.raises(ActuateMethodMissing):
            sim.step([action])

    def test_agent_action_with_attribute_error(self) -> None:
        """Ensures the simulator doesn't swallow agent errors from actuator methods."""

        def actuate_look_up(*args, **kwargs):  # noqa: ARG001
            # Simulate an attribute error as from a programming mistake
            raise AttributeError("AgentMock does not have attribute 'foo'")

        agent_mock = Mock(id=AGENT_ID)
        agent_mock.actuate_look_up = Mock(side_effect=actuate_look_up)
        agent_mock.max_sensor_resolution = DEFAULT_RESOLUTION
        AgentMockClass = Mock(return_value=agent_mock)  # noqa: N806
        sim = MuJoCoSimulator(
            agents=[partial(AgentMockClass, sensor_configs={})],
            data_path=None,
            raise_actuate_missing=False,
        )
        action = LookUp(AGENT_ID, rotation_degrees=5.0)

        with sim, pytest.raises(AttributeError):
            sim.step([action])

    @given(
        width_1=st.integers(min_value=1, max_value=64),
        height_1=st.integers(min_value=1, max_value=64),
        width_2=st.integers(min_value=1, max_value=64),
        height_2=st.integers(min_value=1, max_value=64),
    )
    @settings(deadline=1000)
    def test_renderer_for_res_returns_different_renderers(
        self,
        width_1,
        height_1,
        width_2,
        height_2,
    ) -> None:
        """When different resolutions are requested, renderers should be different."""
        assume(width_1 != width_2 or height_1 != height_2)

        sim = MuJoCoSimulator()

        renderer_1 = sim.renderer_for_res(Resolution2D(height=height_1, width=width_1))
        renderer_2 = sim.renderer_for_res(Resolution2D(height=height_2, width=width_2))

        assert renderer_1 is not renderer_2
        assert renderer_1.width == width_1
        assert renderer_1.height == height_1
        assert renderer_2.width == width_2
        assert renderer_2.height == height_2

    @given(
        width=st.integers(min_value=1, max_value=64),
        height=st.integers(min_value=1, max_value=64),
    )
    @settings(deadline=1000)
    def test_renderer_for_res_returns_same_renderer(self, width, height) -> None:
        """When the same resolutions are requested, renderers should be same object."""
        sim = MuJoCoSimulator()

        renderer_1 = sim.renderer_for_res(Resolution2D(height=height, width=width))
        renderer_2 = sim.renderer_for_res(Resolution2D(height=height, width=width))

        assert renderer_1 is renderer_2
        assert renderer_1.width == width
        assert renderer_1.height == height
