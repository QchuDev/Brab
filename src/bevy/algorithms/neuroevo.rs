use crate::{
    bevy::{agent::Brain, fitness::Fitness},
    evolution::Mutator,
    network::{config::NetworkConfig, neural_network::NeuralNetwork},
};
use bevy::prelude::*;

// By decision we will not save ALL the passed generations, its to much data to be stored
// ... only 1 buffer, with the current generation. Then at the end and pass of the next the results
// will be save into a file, next to the best NN configuration.

#[derive(Event)]
pub struct NextGeneration;

// Generations buffer
#[derive(Resource)]
pub struct GenerationBuffer(Vec<Entity>); // we save the entities with Brain and Fitness only
impl Default for GenerationBuffer {
    fn default() -> Self {
        Self(vec![]) // empty list by default
    }
}

#[derive(Resource)]
struct EliteAmmount(pub usize);

// Plugin
pub struct NeuroEvo {
    pub best: usize, // how many best are selected
}
impl Plugin for NeuroEvo {
    fn build(&self, app: &mut App) {
        // here we suppose that the entities with the Brain and Fitness are already spawned
        app.insert_resource(GenerationBuffer::default())
            .insert_resource(EliteAmmount(self.best))
            .add_systems(PostStartup, setup_generation)
            .add_observer(next_generation);
    }
}

/// Queries the current living agents and stores them into Generations resource
fn setup_generation(
    agents: Query<Entity, (With<Brain>, With<Fitness>)>,
    mut gen_buffer: ResMut<GenerationBuffer>,
) {
    gen_buffer.0 = agents.iter().collect();
}

/// Upon triggering the NextGeneration event, this method consumes the resource 'Generations' to
/// mutate the worst brains to ones near the best
fn next_generation(
    _: On<NextGeneration>,
    mut gen_buffer: ResMut<GenerationBuffer>,
    mut agents: Query<(&mut Brain, &Fitness)>,
    elite_ammount: Res<EliteAmmount>,
) {
    // sort buffer to have the ones with greater fitness first
    gen_buffer.0.sort_by_key(|e| {
        agents
            .get(*e)
            .map(|(_, fitness)| fitness.0)
            .unwrap_or(f32::MAX);
    });
    gen_buffer.0.reverse();

    // get the best nns
    let better_nns = Vec::from_iter(
        agents
            .iter()
            .take(elite_ammount.0)
            .map(|(b, _)| b.0.clone()),
    );

    // update only the remaining
    let mut c = 0;
    for e in gen_buffer.0.iter().skip(elite_ammount.0) {
        if let Ok((mut brain, _)) = agents.get_mut(*e) {
            c += 1;
            let better_nn = better_nns.get(c % elite_ammount.0).unwrap().clone();

            // call mutator
            brain.0 = Mutator::mutate(better_nn, 0.05, 10.);
            println!("Updated NNs: {c}");
        }
    }
}
