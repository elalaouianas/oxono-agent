# Oxono AI Agent

Adversarial search project developed for **LSINC1361 Artificial Intelligence** at **UCLouvain**.

This repository contains our Oxono-playing agent, built for the course tournament and optimized under strict contest constraints: Python-only implementation, no multithreading, and a limited memory budget.

**Result:** finished **2nd out of 115 teams** in the final UCLouvain tournament for this project.

## Project Overview

Oxono is a two-player board game where each move combines:

- moving one of two totems on a 6x6 board
- placing a matching piece next to the moved totem
- trying to align 4 pieces by color or by symbol

The objective of this project was to design a competitive AI agent able to manage a global time budget, search deeply, and remain robust in tournament conditions.

## What I Built

The final agent is based on **Principal Variation Search (PVS)** with several performance and strength improvements:

- iterative deepening with time allocation per move
- transposition table
- Zobrist hashing
- aspiration windows and null-window search
- reverse futility pruning
- late move reduction
- killer, counter, and history heuristics for move ordering
- incremental evaluation
- custom mutable game state with in-place apply/undo
- opening book for the first plies

The focus was not just theoretical correctness, but practical strength per second of compute.

## Why This Project Matters

This project is a good representation of the kind of work I want in an AI/engineering portfolio:

- turning search theory into a competitive implementation
- profiling and optimizing under time and memory constraints
- making tradeoffs between evaluation quality and search depth
- building tooling to test, benchmark, and compare agent versions reliably

## Repository Structure

- `src/my_agent.py`: contest entry point
- `src/files_21861900_33702200/`: final search engine and support modules
- `src/manager.py`: run games between agents
- `src/visual_manager.py`: play or watch games in a GUI
- `src/replayer.py`: replay saved games
- `src/sprt.py`: compare agents with sequential probability ratio tests
- `src/tests/`: consistency and evaluation tests
- `src/bench/`: benchmark scripts

## Run Locally

1. Install Python **3.12** or **3.13**
2. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Then move into `src/`.

### Play or visualize games

```bash
python3 visual_manager.py -p0 human -p1 my_agent.py
```

```bash
python3 manager.py -p0 my_agent.py -p1 random_agent.py
```

```bash
python3 replayer.py <log_file>
```

### Compare two agents

```bash
python3 sprt.py -p0 random_agent.py -p1 my_agent.py
```

### Run tests

```bash
python3 -m unittest discover -s "./tests" -p "*.py" -v
```

## Notes

- The GUI uses `pygame`.
- Benchmark and SPRT scripts were used to validate changes before integrating them into the final agent.
- Some submission artifacts are kept in the repository for reference, but the main development code lives under `src/`.
