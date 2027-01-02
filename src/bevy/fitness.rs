use crate::bevy::agent::{Action, Brain, Observation};
use bevy::prelude::*;

#[derive(Component, Clone)]
pub struct Fitness(pub f32);

pub fn add_fitness_to_agents(
    mut commands: Commands,
    agents: Query<Entity, (With<Observation>, With<Brain>, With<Action>)>,
) {
    // adds Fitness to all agents
    for agent_id in agents {
        commands.entity(agent_id).insert(Fitness(0.));
    }
}
