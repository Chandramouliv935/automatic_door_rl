import numpy as np

states = [0, 1, 2]

# Actions: 0 = Close, 1 = Open, 2 = Wait
actions = [0, 1, 2]

# Discount factor
gamma = 0.9

# Transition probabilities P[s][a][s']
P = {
    0: {  # No one
        0: [0.8, 0.2, 0.0],  # stay closed
        1: [0.8, 0.2, 0.0],  # open
        2: [0.8, 0.2, 0.0]   # wait
    },
    1: {  # Approaching
        0: [0.1, 0.6, 0.3],
        1: [0.1, 0.6, 0.3],
        2: [0.1, 0.6, 0.3]
    },
    2: {  # At door
        0: [0.0, 0.2, 0.8],
        1: [0.0, 0.2, 0.8],
        2: [0.0, 0.2, 0.8]
    }
}

# Rewards R[s][a]
R = {
    0: {0: 0,   1: -5,  2: -1},
    1: {0: -2,  1: 5,   2: -1},
    2: {0: -10, 1: 10,  2: -1}
}

# Initialize policy randomly
policy = {s: np.random.choice(actions) for s in states}

# Initialize value function
V = np.zeros(len(states))


def policy_evaluation(policy, V):
    theta = 0.0001
    while True:
        delta = 0
        for s in states:
            v = V[s]
            a = policy[s]
            V[s] = sum(P[s][a][s_next] * 
                       (R[s][a] + gamma * V[s_next]) 
                       for s_next in states)
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V


def policy_improvement(V, policy):
    policy_stable = True
    for s in states:
        old_action = policy[s]

        # Compute Q(s,a) for all actions
        Q_values = []
        for a in actions:
            q = sum(P[s][a][s_next] * 
                    (R[s][a] + gamma * V[s_next]) 
                    for s_next in states)
            Q_values.append(q)

        best_action = np.argmax(Q_values)
        policy[s] = best_action

        if old_action != best_action:
            policy_stable = False

    return policy, policy_stable


# Policy Iteration
iteration = 0
while True:
    iteration += 1
    print(f"\nIteration {iteration}")

    V = policy_evaluation(policy, V)
    policy, stable = policy_improvement(V, policy)

    print("Value Function:", V)
    print("Policy:", policy)

    if stable:
        break

print("\nOptimal Policy Found!")
for s in states:
    action_map = {0: "Close", 1: "Open", 2: "Wait"}
    print(f"State {s}: {action_map[policy[s]]}")
