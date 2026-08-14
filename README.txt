Datasets to accompany "Resolving catastrophic error bursts from cosmic rays in large arrays of superconducting qubits"

Datasets are organised into 3 groups; MAIN, FAST and T1

# MAIN
These datasets consist of the raw data used in Figures 1 and 2, and Supplementary Figures S1, S2 and S3.

Each main dataset represents a standard RReCS experiment of 600_000 cycles, with a sampling interval of 100us and a total time of 60 seconds. The time between state preparation and measurement is 1us.

Each main dataset is a csv with the following columns:
 0. cycle number
 1. time since start of experiment, in us
 2..28 the measured bit value for a given qubit in that cycle
 28. The total number of measurements reporting '1' in this cycle 

# FAST
These datasets consist of the raw data used in Figure 3 and Supplementary Figure S4.

Each fast dataset represents a faster RReCS experiment of 1_000_000 cycles, with a sampling interval of 3us and a total time of 3 seconds. The time between state preparation and measurement is 1us.

Each fast dataset is a csv with the following columns:
 0. cycle number
 1. sampling time = 1us
 2..28 the measured bit value for a given qubit in that cycle
 29. The total number of measurements reporting '1' in this cycle
 
# T1
These datasets consist of the raw data used in Figure 4.

Each fast dataset represents a Time-multiplexed RReCS experiment of 100_000 cycles, with a sampling interval of 100us and a total time of 50 seconds. In each cycle 5 measurements are taken, with a time between state preparation and measurement varying between 0 and 2us.

Each fast dataset is a csv with the following columns::
 0. cycle number
 1. sampling time = 1us
 2..28 the measured bit value for a given qubit for that cycle and for this sampling time
 29. The total number of measurements reporting '1' in this cycle for this sampling time
 
# Qubit Locations
The qubits used are laid out in a square lattice, with ~1mm pitch distance between neighoburing qubits, center to center.

In all datasets, the columns including readout values for individual qubits are arranged in the same order, indicated below by a grid reference in the format row_column

2. 2_7
3. 3_6
4. 3_7
5. 3_8
6. 3_9
7. 4_5
8. 4_7
9. 4_8
10. 5_4
11. 5_5
12. 5_6
13. 5_7
14. 5_8
15. 6_3
16. 6_4
17. 6_5
18. 6_6
19. 6_7
20. 7_2
21. 7_3
22. 7_4
23. 7_5
24. 7_6
25. 8_3
26. 8_4
27. 8_5
