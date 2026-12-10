use sorted_vec::SortedVec;

use crate::{evolution::agent::Agent, network::config::NetworkConfig};

#[derive(Clone)]
pub struct Population(Vec<Agent>);
impl Population {
    pub fn new(base_config: NetworkConfig, num_agents: usize) -> Self {
        let mut new_nns = vec![];
        for _ in 0..num_agents {
            new_nns.push(Agent::new(base_config.clone()));
        }

        Self(new_nns)
    }

    pub fn keep_best(&mut self, n: usize) -> Population {
        let population_len = self.0.len();

        // All case
        if n >= population_len {
            return Population(self.0.clone());
        }

        let new_population = &mut self.take_best_reset(n);
        let created_agents = &mut vec![];

        // Populate the missing
        for i in n..population_len {
            created_agents.append(&mut vec![Agent::from_mutation(&new_population[i % n])]);
        }

        new_population.append(created_agents);

        Population(new_population.clone())
    }

    pub fn size(&self) -> usize {
        self.0.len()
    }

    pub fn get_best(&self, n: usize) -> Vec<Agent> {
        let sorted = &mut SortedVec::from_unsorted(self.0.clone()).to_vec();
        sorted.reverse();
        sorted.truncate(n);
        sorted.to_vec()
    }

    pub fn take_best_reset(&self, n: usize) -> Vec<Agent> {
        let mut best = self.get_best(n);
        best.iter_mut().for_each(Agent::reset_score);
        best
    }

    pub fn get_mut_agents(&mut self) -> Vec<&mut Agent> {
        Vec::from_iter(self.0.iter_mut())
    }
}
