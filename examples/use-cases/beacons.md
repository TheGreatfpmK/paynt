---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Which sensors does a robot need?

A robot has to find its way to a goal, but the agent does not observe precisely where it is. What it observes depends on its sensors. Usually the sensors are fixed first, which
gives a POMDP, and then one looks for a policy. Here, PAYNT chooses the sensors and the policy together, so that the robot needs as few steps as possible.

[Konsta et al.](https://arxiv.org/abs/2405.10768) call this the *optimal observability problem*. We first solve an example from their paper. Then we place
beacons that the robot can sense from several cells. (A related problem, where the goal has to be reached with probability 1, was studied by
[Chatterjee et al.](https://arxiv.org/abs/1710.00675))

## One observation per cell

The robot starts anywhere on a 3x3 grid but at the goal. Every cell shows one of two observations, and the policy chooses one action for each observation. Which
observation should each cell show, and what should the robot do when it sees it?

The model is an MDP ([small-grid.prism](../models/small-grid/small-grid.prism)). A move depends on two decisions: which observation the cell shows, and which
action the policy chooses for it. In a [standard coloring](../basics/03-colored-mdps.md), a choice belongs to one value of each parameter that it depends on, so
the model has a copy of every move for each observation: `up1` is the move up after observation 1, and `up2` the one after observation 2.

```{code-cell} python3
import itertools

import paynt
import z3

mdp = paynt.build_model("../models/small-grid/small-grid.prism")
print(mdp.nr_states, "states,", mdp.nr_choices, "choices")
```

The parameters are these decisions, and the coloring connects each copy of a move with the two that it depends on:

```{code-cell} python3
MOVES = ["up", "down", "right", "left"]
OBSERVATIONS = [1, 2]
CELLS = [(x, y) for x in range(3) for y in range(3) if (x, y) != (2, 0)]

space = paynt.ParameterSpace()
for x, y in CELLS:
    space.add_parameter(f"observation in ({x},{y})", OBSERVATIONS)
for observation in OBSERVATIONS:
    space.add_parameter(f"action for observation {observation}", MOVES)

builder = paynt.ColoringBuilder.for_model(mdp, space)
for (x, y), move, observation in itertools.product(CELLS, MOVES, OBSERVATIONS):
    shown = builder.option_is(f"observation in ({x},{y})", observation)
    chosen = builder.option_is(f"action for observation {observation}", move)
    builder.color(builder.choices(f"{move}{observation}", x=x, y=y), z3.And(shown, chosen))

problem = paynt.from_coloring(mdp, space, builder.build(), 'R{"steps"}min=? [F "goal"]')
result = paynt.synthesize(problem)
print(f"{result.value:.2f} steps")
```

No policy can be better: a robot that knows its position also needs 2.25 steps on average. One observation stands for *right*, the other for *down*:

```{code-cell} python3
:tags: [hide-input]

import matplotlib.pyplot as plt

ARROWS = {"up": "↑", "down": "↓", "right": "→", "left": "←"}
COLORS = ["#257de0", "#f47230", "#00b894"]


def draw_grid(width, height):
    figure, axes = plt.subplots(figsize=(0.8 * width, 0.8 * height))
    axes.set(xlim=(-0.5, width - 0.5), ylim=(-0.5, height - 0.5), xticks=range(width), yticks=range(height), xlabel="x", ylabel="y")
    axes.set_xticks([x + 0.5 for x in range(width)], minor=True)
    axes.set_yticks([y + 0.5 for y in range(height)], minor=True)
    axes.grid(which="minor", color="#d0d0d0")
    axes.tick_params(which="both", length=0)
    return axes


def draw_cell(axes, x, y, text, colors):
    for color in colors:
        axes.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color=color, alpha=0.3, linewidth=0))
    axes.text(x, y, text, ha="center", va="center", fontsize=18 if text in ARROWS.values() else 11)


found = result.assignment.to_dict()
axes = draw_grid(3, 3)
draw_cell(axes, 2, 0, "goal", [])
for x, y in CELLS:
    observation = found[f"observation in ({x},{y})"]
    draw_cell(axes, x, y, ARROWS[found[f"action for observation {observation}"]], [COLORS[observation - 1]])
plt.show()
```

## Comparison with an SMT encoding

Konsta et al. consider two versions of the problem. In the first one, every cell shows one of $B$ observations, as above. In the second one, *sensor selection*, at
most $B$ cells get a sensor that shows the position of the robot, and the robot cannot tell the other cells apart. They encode both versions as a formula for an
SMT solver, which decides whether a given expected number of steps can be reached.

The table compares PAYNT with Z3 5.5 on this encoding, for the instances from Table 2 of their paper: lines (L), grids (G) and mazes (M). The minimal expected number
of steps is $\tau$. Z3 needs two runs: one finds a solution with at most $\tau$ steps, and the other one proves that fewer steps are impossible. PAYNT finds
$\tau$ and proves that it is minimal in one run, and $\tau$ does not have to be known. All times are in seconds, on the same machine and with one core. TO stands
for more than 15 minutes.

| One of $B$ observations in every cell | Cells | $B$ | $\tau$ | Z3, $\leq \tau$ | Z3, $< \tau$ | Z3, total | PAYNT, ar | PAYNT, smpmc |
|---|---|---|---|---|---|---|---|---|
| L(9) | 9 | 2 | 2.50 | 0.1 | 0.1 | **0.2** | 1.0 | 1.0 |
| L(377) | 377 | 2 | 94.50 | 51.6 | 101.5 | 153.1 | **1.5** | 8.2 |
| G(24) | 576 | 2 | 23.04 | 51.5 | 101.1 | 152.6 | **3.0** | 163.0 |
| M(39) | 96 | 4 | 32.80 | 25.4 | 48.5 | 73.9 | **1.5** | TO |

| Sensors in at most $B$ cells | Cells | $B$ | $\tau$ | Z3, $\leq \tau$ | Z3, $< \tau$ | Z3, total | PAYNT, ar | PAYNT, smpmc |
|---|---|---|---|---|---|---|---|---|
| L(7) | 7 | 3 | 2.00 | 0.1 | 0.4 | **0.5** | 1.0 | 1.0 |
| L(193) | 193 | 96 | 48.50 | 52.0 | 100.3 | 152.3 | **1.9** | 22.4 |
| G(15) | 225 | 14 | 14.06 | 52.6 | 141.1 | 193.7 | 134.3 | **23.8** |
| M(49) | 121 | 72 | 41.30 | 50.9 | 100.3 | 151.2 | TO | **93.8** |

Which engine of PAYNT is faster depends on the problem, so it is worth trying both.

## Beacons that are sensed from several cells

In sensor selection, the robot senses a sensor only in the cell where it is placed. Inspired by this problem, we now place beacons that are also sensed in the cells
around them.

The robot is put down anywhere in a room of 7x5 cells, and its home is in the middle. A move fails with probability 0.1. The robot only senses which beacons
are close, at most two steps away. How many beacons does it need, where should they be, and what should the robot do when it senses them?

The model is the robot in the room, without any sensors ([grid.prism](../models/grid/grid.prism)):

```{code-cell} python3
WIDTH, HEIGHT, RANGE = 7, 5, 2

mdp = paynt.build_model("../models/grid/grid.prism")
print(mdp.nr_states, "states,", mdp.nr_choices, "choices")
```

The beacons are called A, B and C. The parameters are the position of every beacon, and one move for every set of beacons that the robot may sense at the same time.
With $K$ beacons, there are $2^K$ such sets, which are the observation classes:

```{code-cell} python3
SETS = {
    "A": ["", "A"],
    "AB": ["", "A", "B", "AB"],
    "ABC": ["", "A", "B", "C", "AB", "AC", "BC", "ABC"],
}


def make_parameters(beacons):
    space = paynt.ParameterSpace()
    for b in beacons:
        space.add_parameter(f"x_{b}", list(range(WIDTH)))
        space.add_parameter(f"y_{b}", list(range(HEIGHT)))
    for s in SETS[beacons]:
        space.add_parameter(f"move_{s}", MOVES)
    return space
```

The coloring says which parameter values enable which choice of the MDP. A move is enabled in the cell $(x, y)$ if, for some set of beacons, the robot senses exactly
these beacons, and the policy chooses this move for them. This is a formula over the parameters and the position of the robot, and one formula per move is enough
for the whole model:

```{code-cell} python3
def make_coloring(space, beacons):
    builder = paynt.ColoringBuilder.for_model(mdp, space)
    x, y = builder.state_variable("x"), builder.state_variable("y")

    def close(b):  # beacon b is close enough to be sensed
        return z3.Abs(builder.parameter(f"x_{b}") - x) + z3.Abs(builder.parameter(f"y_{b}") - y) <= RANGE

    def sensed(s):  # the robot senses exactly the beacons in s
        return z3.And([close(b) if b in s else z3.Not(close(b)) for b in beacons])

    for move in MOVES:  # the policy chooses this move for the sensed beacons
        builder.color(builder.choices(move), z3.Or([z3.And(sensed(s), builder.option_is(f"move_{s}", move)) for s in SETS[beacons]]))
    return builder.build()
```

PAYNT finds the best positions and moves for one, two and three beacons:

```{code-cell} python3
for beacons in ["A", "AB", "ABC"]:
    space = make_parameters(beacons)
    problem = paynt.from_coloring(mdp, space, make_coloring(space, beacons), 'R{"steps"}min=? [F "home"]')
    result = paynt.synthesize(problem, engine="smpmc", timeout=120)
    answer = f"{result.value:.4f} steps" if result.success else "impossible"
    print(f"{len(beacons)} beacons, {len(SETS[beacons])} observation classes: {answer}{'' if result.stopped_by is None else ' (not proven)'}")
```

With one beacon, some starting positions never lead home, whatever its place and whatever the policy. With two beacons, the robot gets home from everywhere, and
a third one saves half a step on average. A fourth one cannot help: a robot that knows its exact position needs the average distance divided by 0.9, the
probability that a move works, and this is the same number of steps:

```{code-cell} python3
print(f"{sum(abs(x - 3) + abs(y - 2) for x in range(WIDTH) for y in range(HEIGHT)) / (WIDTH * HEIGHT) / 0.9:.4f}")
```

This is the room, with the beacons (triangles), the cells where they are sensed, and the action in every cell:

```{code-cell} python3
:tags: [hide-input]

found = result.assignment.to_dict()
positions = {b: (found[f"x_{b}"], found[f"y_{b}"]) for b in beacons}
color = dict(zip(beacons, COLORS))

axes = draw_grid(WIDTH, HEIGHT)
for x, y in itertools.product(range(WIDTH), range(HEIGHT)):
    sensed = "".join(b for b, (bx, by) in positions.items() if abs(bx - x) + abs(by - y) <= RANGE)
    draw_cell(axes, x, y, "home" if (x, y) == (3, 2) else ARROWS[found[f"move_{sensed}"]], [color[b] for b in sensed])
for b, (x, y) in positions.items():
    axes.plot(x - 0.33, y + 0.33, marker="^", markersize=11, color=color[b])
plt.show()
```

## Why a general coloring?

In the first part, a move depends on two parameters, and two copies of it are enough, one for each observation. Here, a move depends on the positions of all
beacons. A standard coloring over the same parameters needs a copy of every move for every combination of these positions, because a choice belongs to one value
of each parameter that it depends on. A beacon has 35 possible positions, so every beacon multiplies the number of choices by 35. The general coloring keeps the
MDP as it is. The table compares the synthesis times of the engine smpmc for both colorings, with a memory limit of 8 GB:

| Beacons | Choices, standard coloring | Choices, general coloring | Time, standard coloring | Time, general coloring |
|---|---|---|---|---|
| 1 | 4 769 | **145** | < 0.1 s | < 0.1 s |
| 2 | 166 609 | **145** | 13.4 s | **0.8 s** |
| 3 | 5 831 009 | **145** | 525.3 s | **1.8 s** |
| 4 | 204 085 009 | **145** | out of memory | **1.5 s** |

General colorings work with the engines smpmc and cegis, while ar and hybrid need a standard one. A standard coloring is a good choice if a few copies are
enough, as in the first part. If a choice depends on many parameters at once, a general coloring keeps the model small, and the rule can be written down
directly.
