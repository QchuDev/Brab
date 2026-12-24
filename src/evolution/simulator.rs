use std::vec;

use crate::evolution::{
    environment::{BrabEnvironment, EnvStep},
    episode::EpisodeResult,
    population::Population,
};

// NOTE: this will not work, if its for Bevy then should make it for it. By now this module will be
// hidden. Start of brab::bevy --> 23/12/2026
// .
// The main problem with this approach is that it WRAPS the application where it runs. Kinda, as Im
// using bevy it does. So, lets first implement the system to nicely fit into this game engine
//

// How the simulator should do
// 1. Hand env state to agent + get action from it
// 2. Pass action to Env: step(action) -> (new_state, reward, has_finished)
// 3. Update score of agent
// 4. repeat for each agent in population, until env tells to stop
// Once it stops, it couns as an episode.
// We get the episode results (best N agents, highest score, avg score)
pub struct Simulator<T: BrabEnvironment> {
    env: T,
    population: Population,
}

impl<T: BrabEnvironment> Simulator<T> {
    pub fn new(env: T, popu: Population) -> Self {
        Self {
            env: env,
            population: popu,
        }
    }

    pub fn run(&mut self, n_eps: usize, n_best: usize) -> Vec<EpisodeResult> {
        let env = &mut self.env;

        let n_eps = n_eps.max(1);
        let mut all_episode_results = vec![];
        for i in 0..n_eps {
            // println!("Starting episode {i} ...");

            // Some data to retrieve from episode
            let mut highest_score = 0.0;
            let mut avg_score = 0.0;
            let population_size = self.population.size();
            for agent in self.population.get_mut_agents() {
                // 0. Initial state
                let mut current_state = env.reset().0;
                loop {
                    // 1. Feed state to agent
                    let action = agent.get_action(current_state.0);

                    // 2. Pass action to environment
                    let env_result = env.step(action);

                    // 3. Update state + reward to agent
                    match env_result {
                        EnvStep::EnvOk(new_state, reward, has_finished) => {
                            current_state = new_state;
                            agent.add_score(reward);
                            if has_finished {
                                let agent_score = agent.get_score();
                                highest_score = (highest_score as f64).max(agent_score as f64);
                                avg_score += agent_score as f64 / population_size as f64;
                                break;
                            }
                        }
                        // We catch any error at environment step and break the loop
                        EnvStep::EnvError(msg) => {
                            println!("[ERROR] [Episode idx: {i}] {msg}");
                            break;
                        }
                    }
                }
            }
            // Save the data from the
            all_episode_results.push(EpisodeResult(highest_score, avg_score));
            self.population = self.population.keep_best(n_best);

            // println!("Completed Episode {i}");
        }

        all_episode_results
    }
}
