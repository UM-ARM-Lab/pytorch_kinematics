"""Regression tests for joint limits imported from MuJoCo's compiled model."""
import math

import mujoco
import pytest
import torch

import pytorch_kinematics as pk


@pytest.mark.parametrize("joint_type", ["hinge", "slide"])
@pytest.mark.parametrize("attributes,limited", [
    ("", False),
    ('limited="false" range="-1 1"', False),
    ('range="-1 1"', True),
])
def test_mjcf_joint_limits_respect_limited_flag(joint_type, attributes, limited):
    xml = f"""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="moving">
          <joint name="motion" type="{joint_type}" axis="1 0 0" {attributes}/>
          <geom type="sphere" size="0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    assert bool(model.jnt_limited[0]) == limited
    chain = pk.build_serial_chain_from_mjcf(xml, "moving")
    low, high = chain.get_joint_limits()
    assert (low[0], high[0]) == ((-1, 1) if limited else (-math.inf, math.inf))
    values = torch.tensor([[-2.0], [0.25], [2.0]])
    expected = values.clamp(-1, 1) if limited else values
    torch.testing.assert_close(chain.clamp(values), expected)


def test_mjcf_unlimited_slider_reachable_ik_target():
    xml = """
    <mujoco>
      <worldbody>
        <body name="moving">
          <joint name="motion" type="slide" axis="1 0 0"/>
          <geom type="sphere" size="0.1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    chain = pk.build_serial_chain_from_mjcf(xml, "moving").to(dtype=torch.float64)
    target_q = torch.tensor([[0.3]], dtype=torch.float64)
    target = chain.forward_kinematics(target_q)
    solver = pk.PseudoInverseIK(
        chain, retry_configs=torch.zeros_like(target_q),
        max_iterations=20, clamp_to_limits=True,
    )
    solution = solver.solve(target)
    assert solution.converged.item()
    torch.testing.assert_close(solution.solutions.reshape_as(target_q), target_q,
                               atol=1e-3, rtol=0)
