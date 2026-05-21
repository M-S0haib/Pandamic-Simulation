"""
pandemic_abm.py
───────────────
Agent-Based Pandemic Simulation using the SIR epidemiological model.
Built on the Mesa library (v2.x).

Classes
-------
PersonAgent  : individual in the population (S / I / R state)
PandemicModel: grid-based SIR simulation

Public helpers
--------------
run_single_simulation(params, max_steps) → (history_df, stats_dict)
run_batch_simulations(...)               → dataset_df
"""

import random
import numpy as np
import pandas as pd

from mesa import Agent, Model
from mesa.time import RandomActivation
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector


# ─── Constants ───────────────────────────────────────────────────────────────

MOBILITY_MAP: dict[str, int] = {"Low": 1, "Medium": 2, "High": 3}


# ─── Agent ───────────────────────────────────────────────────────────────────

class PersonAgent(Agent):
    """
    Represents a single person in the pandemic simulation.

    Attributes
    ----------
    state           : 'S' (Susceptible), 'I' (Infected), or 'R' (Recovered)
    infection_rate  : probability of transmitting disease per contact
    recovery_rate   : probability of recovering per simulation step
    mobility_steps  : cells moved per step (1=Low, 2=Medium, 3=High)
    """

    def __init__(
        self,
        unique_id: int,
        model: "PandemicModel",
        state: str,
        infection_rate: float,
        recovery_rate: float,
        mobility_steps: int,
    ):
        super().__init__(unique_id, model)
        self.state = state
        self.infection_rate = infection_rate
        self.recovery_rate = recovery_rate
        self.mobility_steps = mobility_steps

    # ── Movement ──────────────────────────────────────────────────────────

    def move(self) -> None:
        """Move to a random neighbouring cell (repeated by mobility level)."""
        for _ in range(self.mobility_steps):
            neighbours = self.model.grid.get_neighborhood(
                self.pos, moore=True, include_center=False
            )
            new_pos = self.random.choice(neighbours)
            self.model.grid.move_agent(self, new_pos)

    # ── Infection spread ──────────────────────────────────────────────────

    def try_infect_neighbours(self) -> None:
        """Attempt to infect susceptible agents in the same/adjacent cell."""
        if self.state != "I":
            return
        neighbours = self.model.grid.get_neighbors(
            self.pos, moore=True, include_center=False
        )
        for neighbour in neighbours:
            if neighbour.state == "S":
                if self.random.random() < self.infection_rate:
                    neighbour.state = "I"

    # ── Recovery ──────────────────────────────────────────────────────────

    def try_recover(self) -> None:
        """Stochastic recovery attempt each step."""
        if self.state == "I":
            if self.random.random() < self.recovery_rate:
                self.state = "R"

    # ── Step ──────────────────────────────────────────────────────────────

    def step(self) -> None:
        self.move()
        self.try_infect_neighbours()
        self.try_recover()


# ─── Model ───────────────────────────────────────────────────────────────────

class PandemicModel(Model):
    """
    SIR pandemic simulation on a toroidal MultiGrid.

    Parameters
    ----------
    population       : total number of agents
    infection_rate   : per-contact transmission probability (0–1)
    recovery_rate    : per-step recovery probability (0–1)
    mobility         : 'Low' | 'Medium' | 'High'
    initial_infected : seed infections at t=0
    seed             : random seed for reproducibility
    """

    def __init__(
        self,
        population: int = 500,
        infection_rate: float = 0.3,
        recovery_rate: float = 0.1,
        mobility: str = "Medium",
        initial_infected: int = 5,
        seed: int | None = None,
    ):
        super().__init__()

        # ── Parameters ───────────────────────────────────────────────────
        self.population = population
        self.infection_rate = infection_rate
        self.recovery_rate = recovery_rate
        self.mobility_steps = MOBILITY_MAP.get(mobility, 2)
        self.initial_infected = min(initial_infected, population)
        self.running = True

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # ── Grid & Schedule ──────────────────────────────────────────────
        side = max(20, int(np.sqrt(population * 1.5)))
        self.grid = MultiGrid(side, side, torus=True)
        self.schedule = RandomActivation(self)

        # ── Place Agents ─────────────────────────────────────────────────
        states = ["I"] * self.initial_infected + ["S"] * (population - self.initial_infected)
        random.shuffle(states)

        for uid, state in enumerate(states):
            agent = PersonAgent(
                unique_id=uid,
                model=self,
                state=state,
                infection_rate=infection_rate,
                recovery_rate=recovery_rate,
                mobility_steps=self.mobility_steps,
            )
            self.schedule.add(agent)
            x = self.random.randrange(self.grid.width)
            y = self.random.randrange(self.grid.height)
            self.grid.place_agent(agent, (x, y))

        # ── Data Collection ──────────────────────────────────────────────
        self.datacollector = DataCollector(
            model_reporters={
                "Susceptible": lambda m: sum(
                    1 for a in m.schedule.agents if a.state == "S"
                ),
                "Infected": lambda m: sum(
                    1 for a in m.schedule.agents if a.state == "I"
                ),
                "Recovered": lambda m: sum(
                    1 for a in m.schedule.agents if a.state == "R"
                ),
            }
        )
        self.datacollector.collect(self)  # collect t=0

    # ── Step ──────────────────────────────────────────────────────────────────

    def step(self) -> None:
        """Advance simulation one time step."""
        self.schedule.step()
        self.datacollector.collect(self)
        if sum(1 for a in self.schedule.agents if a.state == "I") == 0:
            self.running = False

    # ── Run ───────────────────────────────────────────────────────────────────

    def run(self, max_steps: int = 300) -> pd.DataFrame:
        """Run until disease-free equilibrium or max_steps reached."""
        for _ in range(max_steps):
            if not self.running:
                break
            self.step()
        return self.datacollector.get_model_vars_dataframe()

    # ── Stats ─────────────────────────────────────────────────────────────────

    def get_final_stats(self, history: pd.DataFrame) -> dict:
        """Compute summary statistics from a completed run."""
        peak_infected = int(history["Infected"].max())
        total_infected = int(self.population - history["Susceptible"].iloc[-1])
        epidemic_duration = int((history["Infected"] > 0).sum())
        outbreak = 1 if peak_infected > 0.20 * self.population else 0
        attack_rate = round(total_infected / self.population * 100, 2)

        return {
            "peak_infected": peak_infected,
            "total_infected": total_infected,
            "epidemic_duration": epidemic_duration,
            "outbreak": outbreak,
            "attack_rate": attack_rate,
        }

    # ── Grid snapshot ─────────────────────────────────────────────────────────

    def get_grid_snapshot(self) -> np.ndarray:
        """
        Return a 2-D array of the grid for visualisation.
        0 = Susceptible, 1 = Infected, 2 = Recovered, -1 = empty
        """
        state_val = {"S": 0, "I": 1, "R": 2}
        arr = np.full((self.grid.width, self.grid.height), -1, dtype=float)
        for cell_contents, (x, y) in self.grid.coord_iter():
            if cell_contents:
                arr[x][y] = state_val.get(cell_contents[0].state, -1)
        return arr


# ─── Public helpers ───────────────────────────────────────────────────────────

def run_single_simulation(params: dict, max_steps: int = 300) -> tuple[pd.DataFrame, dict]:
    """Run one simulation; returns (history_df, stats_dict)."""
    model = PandemicModel(**params)
    history = model.run(max_steps=max_steps)
    stats = model.get_final_stats(history)
    return history, stats


def run_batch_simulations(
    n_runs: int = 100,
    pop_range: tuple = (500, 2000),
    inf_range: tuple = (0.10, 0.90),
    rec_range: tuple = (0.05, 0.30),
    mob_options: list | None = None,
    init_inf_range: tuple = (1, 10),
    max_steps: int = 300,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Execute many simulations across a random parameter space.

    Returns a DataFrame with one row per run, containing both
    input parameters and computed outcome metrics — ready for ML.
    """
    if mob_options is None:
        mob_options = ["Low", "Medium", "High"]

    rows: list[dict] = []

    for i in range(n_runs):
        params = {
            "population": random.randint(*pop_range),
            "infection_rate": round(random.uniform(*inf_range), 3),
            "recovery_rate": round(random.uniform(*rec_range), 3),
            "mobility": random.choice(mob_options),
            "initial_infected": random.randint(*init_inf_range),
            "seed": i,
        }

        try:
            history, stats = run_single_simulation(
                {k: v for k, v in params.items() if k != "seed"},
                max_steps=max_steps,
            )
            row = {
                "population": params["population"],
                "infection_rate": params["infection_rate"],
                "recovery_rate": params["recovery_rate"],
                "mobility": params["mobility"],
                "initial_infected": params["initial_infected"],
                **stats,
            }
            rows.append(row)
        except Exception as exc:
            print(f"[Run {i}] failed: {exc}")

        if progress_callback:
            progress_callback((i + 1) / n_runs)

    return pd.DataFrame(rows)
