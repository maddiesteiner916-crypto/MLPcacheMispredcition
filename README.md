# MLPcacheMispredcition
The neural network constructed in CPE5300CacheProject.py was constructed directly from Labs 2 and 3 from EE 5509. The neural network was further modified for the applications of this projects (layer size, neurons, inputs, etc.).
The binary encoding however was added to the baseline MLP structure.
Within ChampSim's cache.cc file, the csv file was created in the initialize function while try_hit was modified to record PC address, memory address, and hit instances in the csv. handle_miss was similary altered to record
instances of misses for L1D accesses (load instructions) in the csv.
The path name within CPE5300CacheProject.py must be updated for each user in order to identify the correct location and run the csv file.
