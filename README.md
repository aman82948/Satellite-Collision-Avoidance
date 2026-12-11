# Satellite collision avoidance with real orbital data

MFC-III (22MAT220) end-semester project, Theme E (linear algebra + optimisation + probability + quantum search).
Team: Aman Kumar Singh (BL.SC.U4AIE25104), Gora Gaurav (BL.SC.U4AIE25160)

## Run it

```
pip install -r requirements.txt
python run.py
```

`run.py` reads the three datasets, prints the analysis step by step in the terminal, starts a small web server
on `http://localhost:8000` and opens the browser. The page gets every number from the Python program, so it only
works while `run.py` is running. Press **Ctrl+C** in the terminal to stop.

Options: `python run.py --all` also prints the table of every rebuildable CDM event; `--no-browser` starts the
server without opening a browser.

Each dataset file can also be run on its own to show what it reads:

```
python omm_data.py      # orbits: names, epochs, elements, cleaning counts
python satcat_data.py   # object type and country, e.g. how many Indian objects are in orbit
python cdm_data.py      # conjunction events, HIGH / MEDIUM / LOW from the dataset Pc
python quantum.py       # the 16 fixed burns and the Grover search for the default event
python verify.py        # independent checks, all should print PASS
python figures.py       # graphs, heatmaps, confusion matrices for the slides (results/figures)
python figures.py --report   # the same figures in one-column layout for the IEEE report (results/figures_report)
```

## Files

| File | What it does |
|---|---|
| omm_data.py | OMM dataset: cleans the catalogue, SGP4 positions, reads the 2009 history file |
| satcat_data.py | SATCAT dataset: object type and country, joined by NORAD ID |
| cdm_data.py | CDM dataset: groups updates into events, HIGH / MEDIUM / LOW from the Pc in the file |
| orbit_math.py | gradient descent for the closest approach, Gaussian collision probability, smallest burn by convex QP and KKT, Newton gravity + RK4 for the new path |
| quantum.py | Grover's search (4 qubits, H / X / multi-controlled Z gates) for the cheapest safe burn among 16 fixed burns |
| run.py | terminal analysis, web server, opens the browser |
| web/ | the 3-D interface (three.js), drawn from the server's numbers |
| verify.py | checks against exact formulas, brute force, the CDM, SciPy and CVXPY |
| figures.py | every graph, heatmap and confusion matrix, plus CSV tables in results/ |
| data/ | omm.csv, satcat.csv, cdm.csv from Space-Track (up to 3 Dec 2026); collision_2009.csv (Iridium 33 and Cosmos 2251, Feb 2009, gp_history) |
| report/ | the 15-slide PowerPoint, the IEEE report (Word and PDF) and the scripts that build them (node make_slides.js, node make_report.js) |
| results/ | figures, report figures, interface screenshots, CSV tables, verify_output.txt, terminal_output.txt |

## The 2009 collision file

The collision tab needs `data/collision_2009.csv`. To download it again, log in to Space-Track and open:

```
https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/24946,22675/EPOCH/2009-02-07--2009-02-11/orderby/EPOCH%20asc/format/csv
```

## Demo order

1. Run `python run.py` and talk through the terminal output (datasets, risk counts, gradient descent, burn).
2. The browser opens on the **Near miss** tab: COSMOS 1011 and a FENGYUN 1C fragment, HIGH risk in the CDM file.
3. Show the globe: drag to rotate, scroll to zoom, Whole Earth / Follow satellite / Close-up. Use the Country menu
   (e.g. India) and the type checkboxes.
4. Press **Without thruster**, then **Go to closest approach** and use **Step ▶** (or the right arrow key):
   the fragment enters the red safety zone and passes 531 m away.
5. Press **With thruster**, **Replay**, and step through the burn 45 min before: the satellite moves to a new path and
   the fragment passes 2.01 km away (burn 0.221 m/s). Move the sliders; the terminal shows Python recalculating.
6. Bottom panel, **Quantum burn search** tab: press 1 Start, 2 Mark safe burns, 3 Boost safe burns, 4 Measure,
   5 Find cheapest, then **Fly this burn**. The terminal prints each step. Say that the safe burns are found by normal
   calculation first, so this shows Grover's search on our problem, not a speed-up.
7. Open the **Collision** tab: Iridium 33 and Cosmos 2251, 10 Feb 2009 (rebuilt time 16:55:59.8 UTC, 698 m in the
   public orbits, 11.65 km/s). Without thruster they collide; with thruster a 0.235 m/s burn keeps them 2.01 km apart.
8. Optional: run `python verify.py` in a second terminal (30 checks, all PASS).

## Assumptions to state

The dataset risk label comes from the Pc in the CDM file. Our own collision probability uses an assumed position
error of 0.1 / 0.3 / 0.1 km (radial / along-track / cross-track) per object and a 10 m collision radius, because
public orbit data has no covariance. SATCAT does not say whether a payload can still manoeuvre, so the burn is a
what-if study. The break-up cloud after the collision is an illustration.
