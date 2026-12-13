# RhythMe

**Personalized routine shift simulation and detection in aging-in-place smart homes via ambient sensing.**
Course project of SE 498 (AI-Driven Intelligent Systems), University of Illinois Urbana-Champaign.

## About the project

A persistent change in daily routine, such as more night-time toilet trips or fewer outings, is often the first
visible sign of health decline in older adults who live alone. Passive infrared (PIR) motion sensors can observe such
changes at home without cameras or wearables. However, no existing dataset records the same resident before and after
a health change, so a detector for these changes can be neither trained nor evaluated.

RhythMe addresses the missing data and the detection problem together:

- **Simulator.** It starts from the real routines of 50 older adults living alone in CASAS smart homes, changes them
  according to scenarios of health and life changes, and replays them in simulated homes equipped with PIR sensors.
  The size and the time course of each change follow the clinical literature. There are 51 scenarios: 34 health and
  medication conditions, 12 life changes and 5 temporary events. 42 of them cause a persistent shift, and the others
  serve as negative cases. The result is 1,000 one-year trajectories with 141 million PIR events, in which every day
  is labeled as normal, temporary or shift.
- **Detector.** It recognizes the resident's activity in every minute from the PIR events, summarizes each day with
  109 features, compares them with the resident's own baseline, and classifies each day as normal, temporary or
  shift. When shift days persist for a week, it issues a report that says when the shift started, how behavior
  changed, and which conditions the change resembles.

The full description is in the [final report](Final%20Report.pdf).

## Contributions

- A simulation pipeline grounded in real routines and clinical domain knowledge, and a dataset of 1,000 labeled
  one-year PIR trajectories with persistent shifts, temporary disruptions and normal variation.
- A personalized detection method that separates persistent shifts from normal variation and reports the onset, the
  behavior change and the potential diseases.
- A systematic evaluation with baseline comparison, ablation and sensitivity analysis.

## System overview

![RhythMe system diagram: offline data simulation (top) and routine-shift detection (bottom)](system_diagram.png)

*Top: the simulator changes real routines according to disease-informed scenarios and replays them in simulated homes
to produce labeled PIR data. Bottom: the detection pipeline turns PIR events into a routine-shift report.
(Figure 1 of the final report.)*

## Files in this folder

The documents are listed in the order of the course. The proposal and the two assignment write-ups show earlier stages
of the project; the final report describes the final system.

| File | Content |
|---|---|
| [Proposal.pdf](Proposal.pdf) | Project proposal (2 pages): motivation, goal, existing systems, the system planned at the start, its benefits and challenges. |
| [Proposal Slides.pdf](Proposal%20Slides.pdf) | Slides of the proposal presentation (9 slides). |
| [Data Pre-processing and Feature Extraction.pdf](Data%20Pre-processing%20and%20Feature%20Extraction.pdf) | Assignment 2, Part I (2 pages): noise in the CASAS sensor data and annotations and how it is handled, the 33 candidate features per minute, how they are extracted, the evaluation plan, and the characteristics of the output. |
| [AI-Driven Intelligent System.pdf](AI-Driven%20Intelligent%20System.pdf) | Assignment 3, Part I (2 pages): system diagram, system modules, the machine learning methods and why they were chosen, parameter estimation and assumptions. Written when the dataset had 700 trajectories. |
| [Final Presentation Slides.pdf](Final%20Presentation%20Slides.pdf) | Slides of the final presentation (26 slides). |
| [Final Report.pdf](Final%20Report.pdf) | Final report (6 pages): the simulator, the detection pipeline, and the evaluation with baseline comparison, ablation and sensitivity analysis. |
| [system_diagram.png](system_diagram.png) | The system diagram shown above. |
| [code/](code/) | The routine-shift detection part (bottom half of the diagram) with its data: the 1,000 simulated trajectories, four real CASAS homes, the processed data, the source code, the trained models and the results. Its own [README](code/README.md) explains the layout and how to reproduce the results. |
| README.md | This file. |
