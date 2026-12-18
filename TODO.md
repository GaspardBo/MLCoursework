# General
- [ ] Install `uv`, clone the repo, run `uv sync` in **both** `BO_coursework/` and `RL_coursework/` (RL needs `uv sync --locked`)
- [ ] Confirm the notebooks open and the `.venv` kernel is selected
- [ ] Read both README files plus the rules sections of both notebooks
- [X] BO: full names of everyone in `STUDENT_NAMES` in `my_algorithm.py`
- [ ] RL: set the group id in the last notebook cell

---

# BO
- [ ] Define the search space. List the variables (clone, temperature, pH, starting glucose and glutamine, feeds, shifts) and their bounds, and read all of them from lab rather than hard-coding.
- [ ] Make an initial design. Run a space-filling set of experiments (Sobol via sobol_seq, or random). For your lab this means cheap plate screening across clones.
- [ ] Fit a surrogate model. Use a Gaussian process in numpy/scipy: a kernel (e.g. Matérn or RBF) over the continuous variables, a way to handle the clone (categorical kernel or one-hot), and a noise term for the few-percent measurement noise. Fit its hyperparameters by maximising the marginal likelihood.
- [ ] Handle the scales (multi-fidelity). Add a scale term, or a correlation between plate, mini bioreactor and Pilot, so cheap results inform Pilot predictions.
- [ ] Choose an acquisition function. Expected improvement or UCB, ideally divided by experiment cost. It balances exploiting good predictions against exploring uncertain regions.
- [ ] Optimise the acquisition. Sample many candidates (random or Sobol) and refine the best with scipy.optimize. For a batch, build valid rows of exactly lab.batch_sizes[scale].
- [ ] Run the loop. Evaluate the chosen batch on lab, add the data, refit, and repeat until the budget, experiment limit or time guard is hit.
- [ ] Add scoring-specific logic. Make sure a Pilot run happens before the first checkpoint, then keep improving Pilot titer for the later ones.
- [ ] Add safeguards. A time limit well under 5 minutes, budget checks before each batch, and handling for failed batches.
- [ ] Validate. Run several seeds, compare against the two references, and check the algorithm still works if the budget or costs change.

# RL
- [ ] Understand the environment. Check the observation size and what each action dimension controls (heat pump, EV battery), and what the reward trades off (consumption, comfort, battery wear). Actions must lie in [-1, 1].
- [ ] Define a shared policy. One network used by all agents: act(local_obs) maps a single agent's feature vector to an action vector. Keep it small, since the step budget is tight (20k steps per stage), and clip or tanh the output to [-1, 1].
- [ ] Choose the optimisation method. The options, from simplest to most complex:
    - Improve CEM (a gradient-free method that samples policy parameters and keeps the best).
    - Improve REINFORCE with a baseline (policy gradient).
    - Move to an actor-critic or PPO-style method, which is usually more sample-efficient.
- [ ] Write AlgorithmConfig. Put every hyperparameter in it with a default value (learning rate, network size, population size, rollout length, and so on).
- [ ] Write train(env, config, seed, policy=None).
    - Call set_seed(seed).
    - If policy is None, create it; otherwise continue training the one you were given.
    - Collect rollouts from the stage's households, update the policy, and repeat.
    - Return (policy, {}).
- [ ] Respect the budget. Count environment steps and elapsed time, and stop cleanly before 20k steps or 1 minute per stage.
- [ ] Stabilise learning. Normalise observations and returns, use a baseline or value function to reduce variance, and clip gradients.
- [ ] Plan for the curriculum. Each stage adds a household, so avoid forgetting the earlier ones (a low learning rate, or mixing all seen households in every rollout). Half the score is on unseen households, so avoid overfitting: a small network and noise or regularisation help.
- [ ] Make it robust. Check for NaNs and handle edge cases, because a crashed run is penalised. Test several seeds.
- [ ] Evaluate and iterate. Run the full curriculum, read the transfer matrix (train vs unseen), and compare against the CEM and REINFORCE references.
- [ ] Export. Run the last notebook cell to write outputs/submissions/<group>.py, then check that it is self-contained and runs in a fresh process.