# AI-Enhanced Pedestrian Safety System

A simulation-based capstone project that helps autonomous vehicles
anticipate pedestrian crossing behaviour, assess collision risk, and
respond with timely warnings and speed adjustments.

## Overview

Traditional pedestrian-detection systems identify pedestrians in camera
frames, but detection alone does not explain whether a person is likely
to cross the road. This project connects pedestrian detection,
multi-frame tracking, movement analysis, crossing-intention prediction,
risk assessment, and vehicle response in one interpretable pipeline.

The prototype is demonstrated in the **CARLA** simulation environment
and includes a separate safety simulator/dashboard for observing
pedestrian distance, crossing probability, risk level, and vehicle
speed.

> **Project scope:** This is an academic, simulation-based software
> prototype. It has not been validated on real vehicles or in real-world
> road conditions.

## Objectives

-   Create repeatable pedestrian--vehicle scenarios.
-   Detect and track pedestrians across frames.
-   Estimate each tracked pedestrian's crossing probability using an
    LSTM-based prediction stage.
-   Classify risk as **LOW**, **MEDIUM**, or **HIGH**.
-   Adjust the simulated vehicle's speed and display warnings based on
    assessed risk.
-   Include simulated Vehicle-to-Infrastructure (V2I) context in the
    system design.

## System Workflow

1.  **CARLA simulation:** Generates urban-road scenes, pedestrians,
    vehicles, and camera frames.
2.  **Pedestrian detection:** YOLO identifies pedestrians and produces
    bounding boxes and confidence scores.
3.  **Tracking:** Multi-frame tracking associates detections and
    maintains pedestrian identities and movement history.
4.  **Feature extraction:** Movement information such as speed, heading,
    acceleration, and distance is used by later stages.
5.  **Crossing prediction:** An LSTM-based stage estimates the
    probability that each tracked pedestrian will cross.
6.  **Risk assessment:** The risk engine considers crossing probability,
    pedestrian distance, vehicle speed, and available simulated V2I
    context.
7.  **Vehicle response and dashboard:** The prototype slows, stops, or
    resumes the simulated vehicle and displays the current risk and
    warning information.

## Pedestrian Scenarios

The project defines six scenarios in CARLA:

  -----------------------------------------------------------------------
  ID                      Scenario                Description
  ----------------------- ----------------------- -----------------------
  S1                      Normal Walking          Pedestrian walks along
                                                  the pavement without
                                                  entering the road.

  S2                      Normal Crossing         Pedestrian approaches
                                                  the kerb and crosses at
                                                  a steady pace.

  S3                      Sudden Crossing         Pedestrian steps into
                                                  the vehicle's path with
                                                  little warning.

  S4                      Waiting                 Pedestrian waits at the
                                                  kerb or crossing edge.

  S5                      Multiple Pedestrians    Several pedestrians
                                                  move along overlapping
                                                  paths; some cross and
                                                  others do not.

  S6                      Direction Change        Pedestrian changes
                                                  direction toward or
                                                  away from the vehicle's
                                                  path.
  -----------------------------------------------------------------------

## Main Technologies

-   **CARLA** --- urban driving and pedestrian simulation
-   **YOLO** --- pedestrian detection
-   **LSTM** --- temporal crossing-probability prediction
-   **Python** --- CARLA client and perception/model workflow
-   **OpenCV** --- frame handling and visual overlays
-   **MATLAB** --- safety simulator and plots
-   **Vehicle-to-Infrastructure (V2I)** --- simulated road-side-unit,
    crossing-zone, and signal context

The exact versions and licences depend on the installed components.
Refer to the corresponding licence files and dependency records before
redistributing third-party code, model weights, datasets, or video.

## Observed Results

In the report's evaluated **19.6-second simulation run with four
pedestrians**:

-   The predicted crossing probability reached **0.99** for three
    pedestrians.
-   The simulated vehicle slowed from **2.5 m/s to 1.5 m/s**.
-   The vehicle stopped for approximately **1.4 seconds** during
    high-risk situations.
-   The minimum observed separation from a pedestrian was approximately
    **2.7 metres**.
-   Two recorded detection/tracking frames took **34 ms** and **46 ms**
    respectively.

These are observations from the reported run, not broad statistical
performance claims. Precision, recall, and F1-score were not computed on
a held-out evaluation set.

## Logical Project Modules

The report organises the system into these logical modules. Align the
names below with the actual folders and files in this repository:

``` text
project/
├── scenarios/       # CARLA pedestrian and vehicle scenarios
├── perception/      # YOLO detection, tracking, and frame timing
├── features/        # Pedestrian movement-feature extraction
├── prediction/      # LSTM crossing-probability model and inference
├── risk/            # Risk classification and vehicle speed commands
├── v2i/             # Simulated road-side-unit and crossing context
├── dashboard/       # Safety monitor, warnings, and plots
└── README.md
```

## Getting Started

The project report identifies CARLA and its Python API, a YOLO
implementation, deep-learning and computer-vision libraries, and MATLAB
as project dependencies. Exact versions and execution commands should be
taken from the actual source folders and environment used by the team.

1.  Install the versions of CARLA, Python, model/framework libraries,
    OpenCV, and MATLAB required by the project code.
2.  Check the configuration and asset paths used by the CARLA scripts.
3.  Start the CARLA simulator.
4.  Run the relevant scenario and perception scripts from the project
    folders.
5.  Run the safety simulator/dashboard in MATLAB to inspect risk and
    vehicle-response behaviour.

**Before publishing:** Add the verified installation commands,
dependency files, model-weight instructions, and exact run commands for
your current code. Do not commit large generated files, private data, or
third-party assets unless their licences permit redistribution.

## Limitations

-   The prototype has been evaluated through simulation and limited
    recorded-frame checks only.
-   No real vehicle, physical sensor, ECU, or real V2X radio integration
    is included.
-   Precision, recall, F1-score, and a confusion matrix have not yet
    been reported.
-   Repeated seeded runs and confidence intervals have not been
    completed.
-   Small, distant, and overlapping pedestrians may be missed or merged.
-   The V2I spoofing/plausibility security check is specified but was
    not implemented or tested in the reported work.
-   The reported results come from a limited run and should not be
    interpreted as proof of real-world safety.

## Future Work

-   Evaluate detection and prediction using larger, appropriately
    licensed datasets.
-   Report precision, recall, F1-score, and confusion matrices on a
    held-out test set.
-   Run repeated experiments with fixed seeds and different pedestrian
    densities.
-   Improve handling of occlusion, small pedestrians, hesitation, and
    sudden movement.
-   Add smoother, jerk-limited vehicle speed control.
-   Complete and test V2I message validation and security controls.
-   Validate the system with real-world camera and vehicle data before
    making deployment or safety claims.

## Team

**Institution:** Koneru Lakshmaiah Education Foundation (KLEF), KLEF
College of Engineering\
**Department:** Computer Science and Engineering\
**Project:** AI-Enhanced Pedestrian Safety System\
**Team:** 51\
**Project Guide:** Maganti Syamala, Assistant Professor, Department of
CSE\
**Academic Year:** 2026--2027

-   S. Venkata Naga Sravya
-   P. Yavanika
-   S. Naga Sahithya
-   K. Suryateja

## Acknowledgements

We acknowledge the open-source communities behind CARLA, YOLO, and the
deep-learning and computer-vision libraries used in this project, along
with the authors of the research studies that informed the system
design.

## Disclaimer

This repository documents an academic prototype for learning and
research. It is not a certified automotive safety system and must not be
used to control a real vehicle.
