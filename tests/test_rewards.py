"""Tests for the reward terms, on hand-made transitions."""

import jax.numpy as jnp
import numpy as np

from cf_avoid_rl.tasks.rewards import (
    Transition,
    action_change,
    body_rate,
    obstacle_proximity,
    yaw_alignment,
    yaw_error,
)
from cf_avoid_rl.tasks.scenarios import rotation_from_euler

DT = 0.01


def transition(**changes) -> Transition:
    """A hovering drone facing +x, far from obstacles; `changes` replaces some fields."""
    fields = {
        "previous_distance_to_goal": jnp.array(2.0),
        "distance_to_goal": jnp.array(2.0),
        "reached_goal": jnp.array(False),
        "crashed": jnp.array(False),
        "clearance": jnp.array(jnp.inf),
        "rotation": jnp.eye(3),
        "velocity": jnp.zeros(3),
        "angular_velocity": jnp.zeros(3),
        "action": jnp.zeros(4),
        "previous_action": jnp.zeros(4),
    }
    fields.update(changes)
    return Transition(**fields, dt=DT, proximity_margin=0.3)


def test_obstacle_proximity_rises_from_the_margin_to_contact():
    assert obstacle_proximity(transition()) == 0.0  # no obstacle
    assert obstacle_proximity(transition(clearance=jnp.array(0.5))) == 0.0  # beyond the margin
    np.testing.assert_allclose(obstacle_proximity(transition(clearance=jnp.array(0.15))), 0.5 * DT)
    np.testing.assert_allclose(obstacle_proximity(transition(clearance=jnp.array(-0.1))), DT)


def test_yaw_error_wraps_around():
    facing = rotation_from_euler(0.0, 0.0, np.deg2rad(179.0))
    flying = jnp.array([np.cos(np.deg2rad(-179.0)), np.sin(np.deg2rad(-179.0)), 0.0])
    np.testing.assert_allclose(yaw_error(jnp.asarray(facing), flying), np.deg2rad(2.0), atol=1e-6)


def test_yaw_alignment_rewards_facing_the_direction_of_flight():
    forward = jnp.array([2.0, 0.0, 0.5])  # 2 m/s horizontally, along the heading
    np.testing.assert_allclose(yaw_alignment(transition(velocity=forward)), 2.0 * DT, rtol=1e-6)
    sideways = jnp.array([0.0, 2.0, 0.0])  # 90 degrees off
    np.testing.assert_allclose(
        yaw_alignment(transition(velocity=sideways)), 2.0 * np.exp(-np.pi / 2) * DT, rtol=1e-6
    )
    assert yaw_alignment(transition()) == 0.0  # hovering earns nothing


def test_body_rate_and_action_change():
    spinning = transition(angular_velocity=jnp.array([1.0, 2.0, 0.0]))
    np.testing.assert_allclose(body_rate(spinning), 5.0 * DT)
    changed = transition(action=jnp.array([0.5, 0.0, 0.0, 0.0]), previous_action=jnp.zeros(4))
    np.testing.assert_allclose(action_change(changed), 0.25 * DT)
