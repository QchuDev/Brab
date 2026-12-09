use crate::{evolution::agent::Agent, network::config::NetworkConfig};
use sorted_vec::SortedVec;

#[derive(Clone)]
pub struct Generation {
    nns: SortedVec<Agent>,
    capacity: usize,
}
impl Generation {
    pub fn new(base_config: NetworkConfig, new_capacity: usize) -> Self {
        let mut new_nns = SortedVec::new();
        for i in 0..new_capacity {
            new_nns.push(Agent::new(i, base_config.clone()));
        }

        Self {
            nns: new_nns,
            capacity: new_capacity,
        }
    }

    pub fn get_best(&self, n: usize) -> Box<Vec<&Agent>> {
        let best = Vec::from_iter(self.nns.iter().take(n));
        Box::new(best)
    }

    /// Passes N best agents to a new Generation of same capacity
    pub fn pass_best(&self, n: usize) -> Generation {
        if n >= self.capacity {
            return self.clone();
        }
        let mut new_nns = SortedVec::new();
        let mut best_agents = vec![];
        for (i, agent) in self.nns.iter().enumerate() {
            if i < n {
                best_agents.push(agent);
                new_nns.push(agent.clone());
                continue;
            }
            let chosen_idx = i % best_agents.len();
            new_nns.push(Agent::from_mutation(
                self.capacity + i + 1,
                best_agents[chosen_idx],
            ));
        }
        Generation {
            nns: new_nns,
            capacity: self.capacity,
        }
    }
}
