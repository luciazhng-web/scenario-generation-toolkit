# Scenario Generation Toolkit

This repository contains standalone Python scripts developed for the master's thesis:

"A Scenario-Based Safety Evaluation Framework for Autonomous Driving at Urban Intersections"

The complete pipeline contains two parts, this is for **Part One**, which is to generate logical scenarios (GeoJSON file).
**Part Two** is integrated with Autoware Mini.
<img width="1733" height="434" alt="00_intro_system_diagram" src="https://github.com/user-attachments/assets/90103017-149b-40b6-a68a-f6c0b64c2a1f" />


## Functionality

- Intersection conflict matrix generation
- YAML scenario description generation
- GeoJSON scenario instantiation

## Structure

- MatrixGeneration/
    - conflict matrix generation
- ScenarioInstantiation/
    - scenario instantiation and GeoJSON export

## Environment

Developed and tested under:
- Windows 11
- Python 3.10

The scripts are expected to be platform-independent but Linux execution has not been fully validated.

## Introduction
**Step 1:** Prepare HD map for city of Tartu, make sure lane_id attribute is avaiable in feature "lanes" (which is the same value as "fid" if visualized in QGIS);

**Step 2:** Check the directory for HD map to be used is updated in the **config.yaml** file. In general, other parameters in the yaml file will be kept as default.

**Step 3:** Run _ColMatrix.py_ and follow the instruction in the terminal:
    1. First, select the target intersection and copy/paste the coordinates in WGS84 of the center (roughly) of the intersection in QGIS.
    2. Confirm the radius.
    3. Provide output directory for YAML files.
<img width="1394" height="319" alt="user_input_01" src="https://github.com/user-attachments/assets/fafc4234-4d1f-4886-8d3f-e71bde350e5f" />

**Step 4:** Confirm the lane_id where you'd like to place ego vehicle (check land_id in QGIS).
<img width="995" height="370" alt="user_input_02" src="https://github.com/user-attachments/assets/fcb29e41-1fe2-4718-a0ce-c46aaa9b621e" />

Then all abstract scenarios (YAML files) will be generated. Next is to generate logical scenarios with **ScenInstantiation.py**.

**Step 5:** Update the YAML file name in the **cfg = load_yaml()** in **main()** (line 289).
<img width="1172" height="335" alt="user_input_03" src="https://github.com/user-attachments/assets/5b1355bf-6377-413f-be9f-2458022d659f" />
(This user experience can be further improved, which will be left as future work)

**Step 6:** Run _ScenInstantiation.py_ to generate corresonding GeoJSON file for each YAML file.

GeoJSON files are the logical scenarios, which will be used to generate concrete scenarios in Autoware Mini.
