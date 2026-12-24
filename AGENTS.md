# ARC-AGI-3 AmadeusZero Agent - Project Knowledge & Roadmap

## 🧠 Core Philosophy
This project uses a reinforcement learning (RL) approach combined with Behavioral Cloning (BC) to solve ARC-AGI tasks through a sequential action space (clicking coordinates and tools), rather than using LLMs or pure program synthesis.

## 🏗️ Architecture History

### AmadeusZero V1 (amadeuszero.py)
* **Design:** 4-layer CNN (shared backbone) -> MaxPool -> LSTM -> Action Head (5 discrete) & Spatial Head (64x64 grid).
* **Flaws Identified & Preserved:**
  * **Memory/Speed Bottleneck:** The CNN output flattened to 65,536 features, causing the LSTM to have ~135 Million parameters. This caused extreme memory usage and slow training.
  * **Reward Math Bug:** Behavioral Cloning applied a discount factor (`gamma=0.997`) continuously across the entire human demonstration (e.g., 340 steps). This degraded target rewards for early levels down to ~0.36, causing the model to underfit human data. **(Fixed in V1)**.
  * **Probability Distortion:** Coordinate probabilities were divided by 4096 and flattened with action probabilities, artificially suppressing coordinate selection to ~16%.
* **Status:** Kept intact to preserve the existing `.pth` checkpoint compatibility.

### AmadeusZero V2 (amadeuszero_v2.py)
* **Optimized LSTM:** Inserted a 1x1 Convolution (`nn.Conv2d(256, 32, kernel_size=1)`) and increased MaxPool to 8x8. This reduced the LSTM input to 2,048 features, dropping the parameter count to ~5M. Training is exponentially faster.
* **Hierarchical Action Head:** Predicts a categorical type (1-6). If type 6 is chosen, it subsequently samples from a spatial coordinate heatmap. This fixes the mathematical probability distortion.
* **Loss Function:** Replaced isolated Binary Cross Entropy (BCE) with categorical Cross-Entropy. This provides a negative gradient to unselected actions, stabilizing RL drift.

## 🚀 The Path Forward: Why MuZero and Graph Exploration?
The user correctly identified that a pure "Reactive" CNN+LSTM cannot reason about unseen ARC puzzles. It can perfectly memorize human demonstrations (BC), but cannot perform deductive reasoning.

**The MuZero Transition:**
MuZero (which mastered Atari and Go) is highly relevant because it combines **Deep RL with Monte Carlo Tree Search (MCTS)**.
For AmadeusZero to truly solve unseen ARC tasks, it must evolve into a MuZero-style architecture:
1. **Representation Network:** Convert the ARC grid into a latent state.
2. **Dynamics Network:** Given a latent state and an action, predict the *next* latent state and the reward (i.e., simulate clicks in its head without interacting with the real environment).
3. **Prediction Network:** Evaluate the value of the latent state and the prior probabilities of actions.
4. **MCTS:** Use the above networks to plan out a sequence of clicks (imagination) before actually executing a move on the real ARC grid.

### 🗺️ The "Graph Explorer" Paradigm
Based on recent ARC-AGI-3 findings ([Graph-Based Exploration for ARC-AGI-3 Interactive Reasoning Tasks - arXiv:2512.24156v1](https://arxiv.org/html/2512.24156v1)), frontier LLMs and pure Deep RL struggle massively with the 96,000 step limits and sparse rewards.
The state-of-the-art solution involves:
1. Treating the game as a **deterministic graph of states**.
2. **Hashing** every visual state visited.
3. Tracking which actions have been attempted from each state hash.
4. **Forcing exploration of new frontiers** by actively masking/blocking MCTS or Random choices from selecting actions that have already been tested in the current state.

Our roadmap includes integrating a rigorous `tested_actions` Graph Explorer layer directly into AmadeusZero's `choose_action` loop to prevent RL stagnation and infinite animation-farming loops.

### AmadeusZero V3 (amadeuszero_v3.py & amadeuszero_legacy1.py)
* **MuZero Integration:** Replaced the LSTM with a full `DynamicsNetwork` to allow internal simulation of next hidden states. Integrated MCTS for action planning.
* **Graph Explorer Implemented:** Integrated state-hashing to track `tested_actions` and penalize revisiting known states to combat policy collapse.
* **Removal of the Expert Map:** The initial V3 implementation (backed up to `amadeuszero_legacy1.py`) utilized an "Expert Map" dictionary mapping visual hashes directly to human actions, bypassing MCTS entirely. This was removed in the final `amadeuszero_v3.py` to strip away the memorization cheat and expose the true planning capability (or lack thereof) of the underlying RL agent.

## 🧩 The Next Frontier: Object-Centric Representation via Slot Attention
With the "Expert Map" crutch removed, the pure pixel-centric CNN+MCTS approach is exposed: it lacks the inherent human bias of "objectness." To achieve true reasoning, the agent must perceive the 2D grid as a collection of interacting shapes, not independent pixels.

To do this while maintaining our strict offline constraint (no LLMs, no massive server compute), the roadmap is moving to **CNN + Slot Attention**:

1. **The CNN Backbone (Feature Extraction):** A standard CNN processes the 64x64 input grid, but instead of outputting an action, it outputs a dense spatial "Feature Map."
2. **Slot Attention Module (Unsupervised Object Discovery):**
   * We initialize $K$ "slots" (e.g., 10 empty buckets/vectors).
   * Using an iterative attention mechanism (typically 3 iterations via a GRU), the slots compete via softmax to bind to features in the CNN feature map.
   * *Result:* The grid pixels are dynamically clustered into distinct objects (e.g., Slot 1 = Red Block, Slot 2 = Green Target, Slot 3 = Background) without any explicit bounding-box supervision.
3. **Integration into MuZero:**
   * The output of the Slot Attention module becomes the "Latent Hidden State."
   * The `DynamicsNetwork` now learns how these $K$ discrete object vectors interact over time, rather than learning how 4096 pixels shift.
   * MCTS simulates future trajectories in this abstract, object-centric space, drastically reducing the search complexity and naturally enabling relational reasoning.

## 🛑 Agent Instructions / Rules
1. **Never alter `amadeuszero.py` structurally.** It must remain compatible with existing `_model.pth` checkpoints. All major structural enhancements belong in `v2` or subsequent versions.
2. **Reward Math:** Ensure episodic reward discounting resets *per level* (`score` change), not continuously across entire multi-level JSONL recordings.
3. **Action Space:** Always treat discrete UI actions (1-5) and spatial coordinates (6) as a hierarchical or properly masked sequence, never as a flat probability distribution divided by grid size.

---

## Migrated Jules Memories

### Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.
- User Directive: Always write code comments in English, regardless of the language used in conversational interactions with the user.
- User Directive: Do not aggressively search for or fix theoretical or math-related bugs in working code unless specifically requested. Avoid changing functional code solely for mathematical pedantry.

### Build, Run & Test

- AmadeusZero v4 integrates a Systematic Exploration (Scanner) phase, overriding MCTS for the first ~20 steps of a new level to systematically test actions and populate an internal Action Effect Tracker.
- In the ARC-AGI-3 benchmark, agents are scored by levels completed with the total number of actions used serving as a tiebreaker. This mandates highly efficient step usage and strict penalties for wasted actions or infinite animation loops.
- The project requires the arc-agi package, which can be installed via uv add arc-agi or pip install arc-agi.
- To run an agent locally for testing or training, use the execution command pattern: python main.py --agent=<agent_name> --game=<game_name> (e.g., python main.py --agent=myagent --game=ls20). Note: The user advises against running the full engine/training tests locally in lightweight environments because it is computationally heavy.
- The user prefers extracting logic to plain Python files (.py) for local testing rather than modifying Jupyter Notebooks (.ipynb) directly.
- For local development and testing, use the ARC-AGI engine in offline mode: from arc_agi import Arcade, OperationMode; arc = Arcade(operation_mode=OperationMode.OFFLINE).

### Architecture & Project Notes

- The project is actively transitioning the AmadeusZero agent towards a MuZero architecture combined with Graph Exploration. amadeuszero_v3.py implements the full architecture including Representation, Dynamics, Prediction networks, MCTS, and state-hashing Graph Explorer tracking. It includes a deterministic Expert Map to bypass MCTS on known states.
- The agent's deterministic Expert Map requires a strictly 100% optimal pruned dataset for Behavioral Cloning to avoid getting trapped in infinite loops on identical static state hashes caused by sub-optimal human paths (e.g., bumping into walls).
- AmadeusZero utilizes a deterministic 'Expert Map' (self.expert_map) built from human demonstrations to bypass MCTS and exactly replicate human actions on known states. This bypass provides computational efficiency, exploits deterministic environments, and rapidly bootstraps the experience buffer with high-reward trajectories.
- AmadeusZero V5 performs Contiguous Shape Clustering using scipy.ndimage.label with 4-way (orthogonal) adjacency to separate disconnected blocks of the same color into individual centroids.
- AmadeusZero V5 implements a Spatial Memory Map (POMDP), maintaining a persistent 64x64 2D integer grid of raw color values to combat darkness and field-of-view limitations by accumulating revealed pixels.
- AmadeusZero V5's Hierarchical MCTS plans over 10 abstract object slots (shrinking the coordinate action space from 4096 to 16 total actions). Selected slots are mapped back to 2D coordinates using the weighted center of mass (centroid) from the Slot Attention weight matrix.
- AmadeusZero V5 persists exploration trackers (action_effect_tracker, salient_coords) across levels of the same game to preserve learned action physics, resetting them only when starting a completely new game.
- Across AmadeusZero agents, action masking logic uses a soft penalty of -5.0 rather than -1e9 to prevent breaking softmax distributions.
- AmadeusZero V5 utilizes a Slot-Centric GRU for Object-Level Temporal Memory. The previous step's slots must be explicitly detached (.detach()) during the forward pass to prevent massive VRAM memory leaks.
- The local source code for the AmadeusZero agents is located in the agents/ directory, notably agents/amadeuszero_v3.py, agents/amadeuszero_legacy1.py, agents/amadeuszero_v4_slot.py, and agents/amadeuszero_v5.py (v5 featuring spatial memory, temporal slots, and hierarchical slot MCTS).
- AmadeusZero v4 uses an Action Effect Tracker (with an Exponential Moving Average) to track frame changes, penalizing or masking actions in MCTS that have historically shown low success rates (<10%).
- AmadeusZero v4 implements Goal Inference via Visual Saliency by detecting rare colored pixels (<5% of the grid) and boosting MCTS prior probabilities for interactions with these salient coordinates.
- In the MuZero Dynamics Network for AmadeusZero (v2/v3), actions are encoded as a 7-channel spatial representation (64x64 grids). In v4's object-centric model, actions are learned flat embeddings that interact natively with object slots inside the Transformer Encoder.
- The Slot Attention module implemented in the project (agents/slot_attention.py) uses cross-attention with a competitive softmax over slots and an iterative GRU update. In v4, abstract object slots are natively processed by a Transformer Encoder in the ObjectDynamicsNetwork, using a SpatialBroadcastDecoder only locally for coordinate prediction.
- AmadeusZero (v1-v3) operates as an end-to-end 'pixel-to-action' Deep RL agent processing raw 64x64 grids, while v4 incorporates Slot Attention to extract unsupervised object-centric representations from the CNN backbone, rather than using a hardcoded Domain Specific Language (DSL).
- The project roadmap (documented in AGENTS.md) includes integrating a CNN backbone with Slot Attention. This will provide object-centric perception without hardcoded human bias while adhering to the hardware constraints (RTX 3060 6GB VRAM) and avoiding heavy LLMs or Transformers.
- The target Kaggle environment for ARC Prize submissions is strictly air-gapped. Solutions must be entirely offline and self-contained, fitting within a 9-hour runtime constraint and explicitly prohibiting external APIs (like GPT-4) or large downloaded models.
- The core research goal for the ARC-AGI agents is to develop true reasoning (System 2 thinking), defined by the user as the ability to form abstract concepts (e.g., 'key', 'door', 'mechanics'), understand causal rules, and deduce logical solutions, rather than simply relying on pixel pattern matching or brute-force MCTS simulation.
- Human demonstration recordings (.json files) are highly valuable and must be maintained. They are used to pre-train (Behavioral Cloning) agent architectures and to construct a deterministic 'Expert Map' oracle, ensuring the agent can perfectly recreate efficient human paths.
- AmadeusZero utilizes a persistent checkpoint system (_save_checkpoint, _load_checkpoint) to retain learned neural network weights and optimizer states across runs and level progressions within the same game. If a valid checkpoint exists on load, it dynamically skips the initial behavioral cloning phase (bc_epochs=0).
- AmadeusZero integrates a 'Graph Explorer' mechanism in MCTS (referenced from arXiv:2512.24156v1). It tracks tested actions per state hash (self.tested_actions) and heavily penalizes/masks them during root expansion to force the exploration of novel actions.
- In AmadeusZero, avoid flat positive rewards for simple frame changes to prevent 'reward farming' (e.g., repeatedly triggering an animation loop). Instead, use a constant step penalty combined with state novelty bonuses based on state visitation frequency (e.g., 1/sqrt(visitation_count)) and terminal win rewards.
- Human demonstration replay buffers in AmadeusZero must apply a backwards-discounted terminal win reward (e.g., +10.0) to correctly teach the Value Network the value of the human's longer path over failing states.
- In the ARC-AGI-3 ls20 environment, the player character is the blue block. Stepping on the '+' symbol changes the avatar's pattern to match the exit door, which is a hard requirement to finish the level. There are also boxes for changing color, and yellow boxes refill the health bar.
- The user's local hardware (laptop RTX 3060 GPU) is prone to severe thermal throttling (overheating >90°C) and has a 6GB VRAM limit. To prevent VRAM exhaustion (OOM) and overfitting, stable configurations are: bc_epochs = 35, Behavioral Cloning chunk_size = 32, and RL training utilizing Truncated BPTT with a maximum of unroll_steps = 5.
- To prevent policy collapse ('spamming' repeated actions) in AmadeusZero agents, use temperature scaling during Softmax action sampling, an increased entropy penalty in the RL loss calculation, and inject Dirichlet noise into the MCTS root node priors to force exploration of all candidate actions (especially spatial coordinate clicks).
- The AmadeusZero v2/v3 architecture uses a hierarchical action space consisting of 6 discrete action types (indices 0-5), where the 6th action (index 5) corresponds to spatial coordinate selection from the remaining coordinate logits.
- Behavioral Cloning in the AmadeusZero agent utilizes an early stopping mechanism based on training loss, stopping training if the loss does not improve for 5 consecutive epochs.
- The AmadeusZero v2 agent architecture implements an Actor-Critic model, utilizing a Value Head to predict state values (expected returns/win probability) alongside the policy action probabilities.
- The primary custom RL agent in the repository is named AmadeusZero (formerly StochasticGoose).
- For ARC-AGI grid environments, architectural patterns that preserve spatial locality are preferred, such as using X/Y meshgrid spatial priors and fully convolutional spatial heatmaps for coordinate actions (rather than dense flattened layers).
- The official documentation reference for the ARC Prize is https://docs.arcprize.org/.
- The repository contains Jupyter Notebooks for ARC-AGI-3 competition submissions, involving reinforcement learning and deep learning models (e.g., PyTorch CNNs).
