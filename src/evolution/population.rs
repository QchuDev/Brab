use sorted_vec::SortedVec;

use crate::{evolution::agent::Agent, network::config::NetworkConfig};

#[derive(Clone)]
pub struct Population(Vec<Agent>);
impl Population {
    pub fn new(base_config: NetworkConfig, n: usize) -> Self {
        let mut new_nns = vec![];
        for _ in 0..n {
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

        let new_population = &mut self.get_best(n);
        let created_agents = &mut vec![];

        // Populate the missing
        for i in n..population_len {
            created_agents.append(&mut vec![Agent::from_mutation(&new_population[i % n])]);
        }

        new_population.append(created_agents);

        // Error Check
        let new_len = new_population.len();
        if population_len != new_len {
            println!(
                "[ERROR] Population ammount changed : p_len {population_len} - new_len {new_len}"
            )
        }

        Population(new_population.clone())
    }

    pub fn size(&self) -> usize {
        self.0.len()
    }

    pub fn get_best(&self, n: usize) -> Vec<Agent> {
        let sorted = &mut SortedVec::from_unsorted(self.0.clone()).to_vec();
        sorted.truncate(n);
        sorted.to_vec()
    }

    pub fn get_mut_agents(&mut self) -> Vec<&mut Agent> {
        Vec::from_iter(self.0.iter_mut())
    }
}
