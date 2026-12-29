import math

import pytest
import torch

import pytorch_kinematics as pk
from pytorch_kinematics.urdf_parser_py.xml_reflection.core import ParseError


def _mount_sdf(joint_type, axis):
    inertial = """
        <inertial>
          <mass>1</mass>
          <inertia>
            <ixx>1</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>1</iyy><iyz>0</iyz><izz>1</izz>
          </inertia>
        </inertial>"""
    return f"""
      <sdf version="1.8">
        <model name="mount">
          <link name="base">{inertial}</link>
          <link name="camera">
            <pose>0.25 0 0 0 0 0</pose>
            {inertial}
          </link>
          <joint name="mount" type="{joint_type}">
            <parent>base</parent><child>camera</child>
            {axis}
          </joint>
        </model>
      </sdf>"""


@pytest.mark.parametrize("axis", ["", "<axis><xyz>0 1 0</xyz></axis>"])
def test_fixed_sdf_joint_axis_optional(axis):
    chain = pk.build_chain_from_sdf(_mount_sdf("fixed", axis))
    assert chain.get_joint_parameter_names() == []
    expected = torch.eye(4).repeat(2, 1, 1)
    expected[:, 0, 3] = 0.25
    actual = chain.forward_kinematics(torch.empty(2, 0))["camera"].get_matrix()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("joint_type", ["prismatic", "revolute"])
def test_movable_sdf_joint_keeps_axis_and_limits(joint_type):
    axis = "<axis><xyz>0 1 0</xyz><limit><lower>-2</lower><upper>2</upper></limit></axis>"
    chain = pk.build_chain_from_sdf(_mount_sdf(joint_type, axis))
    assert chain.get_joint_parameter_names() == ["mount"]
    assert chain.get_joint_limits() == ([-2.0], [2.0])
    expected = torch.eye(4).unsqueeze(0)
    expected[:, 0, 3] = 0.25
    if joint_type == "prismatic":
        angle = 0.5
        expected[:, 1, 3] = 0.5
    else:
        angle = math.pi / 2
        expected[0, :3, :3] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    actual = chain.forward_kinematics(torch.tensor([[angle]]))["camera"].get_matrix()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("joint_type", ["prismatic", "revolute"])
def test_movable_sdf_joint_missing_axis_still_rejected(joint_type):
    with pytest.raises(ParseError, match="axis"):
        pk.build_chain_from_sdf(_mount_sdf(joint_type, ""))
