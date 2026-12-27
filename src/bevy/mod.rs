// HERE GO THE IMPLEMENTATION OF BEVY COMPONETS:
// - Plugins
// - Resources
// - Components
// - Systems
//
// IDEA:
// To make use of Brab-Bevy it should be:
// - Add a Plugin + Configuration
// - Update resources + call events
use crate::network::neural_network::NeuralNetwork;
use bevy::prelude::*;
use nalgebra::DVector;

/// Wrapps he NeuralNetowork to think by consuming the Observation Component & returning ouput into
/// Action Component
#[derive(Component)]
pub struct Brain(pub NeuralNetwork);

/// Feed here the observations made by an Agent to think later
#[derive(Component)]
pub struct Observation(pub DVector<f64>);

/// Retrieve here the ouput action after thinking
#[derive(Component)]
pub struct Action(pub DVector<f64>);

/// Queries (Observation, Brain, Action) entities to write Action by passing Observation to Brain
pub fn think(agents: Query<(&Observation, &mut Brain, &mut Action)>) {
    for (obs, mut brain, mut action) in agents {
        let feed_result = brain.0.feed_forward(obs.0.clone());
        if let Err(err) = feed_result {
            error!(err);
        }
        action.0 = feed_result.unwrap().clone();
    }
}
