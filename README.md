# FWI-code: Kaiser-Windowed Local Time-Window Integration for Full Waveform Inversion

CUDA C++ implementation and synthetic examples (Marmousi-II and Overthrust, with full-bandwidth data and with missing low frequencies) for the manuscript:

> Xie, C., You, X., Song, P., Yu, S., Gao, Y., Wang, S., Wang, X., Qin, Z. *Full Waveform Inversion Based on Kaiser-Windowed Local Time-Window Integration*. Submitted to *Computers & Geosciences*.

Each example runs two inversion steps in sequence:

1. **`ti*.cu` — FWI based on Kaiser-windowed local time-window integration (TIFWI).** Inverts the integrated data starting from a linear velocity model and produces a background velocity model.
2. **`tifwi*.cu` — multiscale conventional FWI.** Uses the result of step 1 as the initial model and refines it in three frequency stages.

Each program is a standalone source file. The two steps are connected only by the velocity model that a `ti*` program writes and the matching `tifwi*` program reads as its initial model.

## Documentation

- [User Guide](docs/USER_GUIDE.md): acquisition geometry, input and output formats, all configurable parameters, and program output.
- [Tutorial](docs/TUTORIAL.md): reading and plotting the results, using your own velocity model, changing the integration parameters, changing the multiscale stages, and running conventional FWI.

## Examples

| Example | Data | Step 1 | Step 2 | Manuscript | Figures |
| --- | --- | --- | --- | --- | --- |
| Marmousi-II | full bandwidth | `marmousi/ti.cu` | `marmousi/tifwi.cu` | Section 3.1.1 | Fig. 7(b), 7(c) |
| Marmousi-II | below 4 Hz removed | `marmousi/ti_4Hz.cu` | `marmousi/tifwi_4Hz.cu` | Section 3.1.2 | Fig. 11(b), 11(c) |
| Overthrust | full bandwidth | `overthrust/ti.cu` | `overthrust/tifwi.cu` | Section 3.2.1 | Fig. 14(b), 14(c) |
| Overthrust | below 5 Hz removed | `overthrust/ti_5Hz.cu` | `overthrust/tifwi_5Hz.cu` | Section 3.2.2 | Fig. 16(b), 16(c) |

Conventional FWI from the linear initial model is run by setting the number of integration passes to zero in the step 1 programs; see [Running conventional FWI](docs/TUTORIAL.md#5-running-conventional-fwi).

The models are extended laterally to reduce boundary artifacts, and the acquisition covers these extensions: Marmousi-II uses 93 shots (all within the target region) and 501 receivers per shot (461 within the target region); Overthrust uses 101 shots (81 within the target region) and 501 receivers per shot (401 within the target region). See [Shots and receivers](docs/USER_GUIDE.md#shots-and-receivers).

## Repository layout

```text
FWI-code/
├── README.md
├── LICENSE
├── .gitignore                     # excludes outputs and compiled programs
├── marmousi/
│   ├── ti.cu, tifwi.cu            # Marmousi-II, full bandwidth
│   ├── ti_4Hz.cu, tifwi_4Hz.cu    # Marmousi-II, below 4 Hz removed
│   └── model_bin/
│       ├── mar2_ext_501_141.bin                          # true model
│       └── mar2_lin_501_141_4400.bin                     # linear initial model
├── overthrust/
│   ├── ti.cu, tifwi.cu            # Overthrust, full bandwidth
│   ├── ti_5Hz.cu, tifwi_5Hz.cu    # Overthrust, below 5 Hz removed
│   └── model_bin/
│       ├── vp_true_ext_nz161_nx501.bin                   # true model
│       └── vp_init_linear_ext_nz161_nx501_2500_5600.bin  # linear initial model
└── docs/
    ├── USER_GUIDE.md
    └── TUTORIAL.md
```

Output directories are created at runtime. Input and output paths are relative, so **run the Marmousi-II programs from `marmousi/` and the Overthrust programs from `overthrust/`**.

## Requirements

- Linux
- NVIDIA GPU with about 4.2 GB of free memory for Marmousi-II and 5.7 GB for Overthrust
- NVIDIA driver, CUDA Toolkit (`nvcc`) and a C/C++ compiler
- Free disk space for the generated outputs: about 4 GB for each Marmousi-II example and about 5 GB for each Overthrust example

Tested configuration: Ubuntu 22.04, CUDA 11.8, one NVIDIA GeForce RTX 4090D (24 GB), Intel Xeon Platinum 8352S CPU (16 vCPUs), 62 GB RAM.

## Compilation

```bash
# Marmousi-II
cd marmousi
nvcc -O3 -arch=sm_89 -use_fast_math ti.cu        -o ti        -lm
nvcc -O3 -arch=sm_89 -use_fast_math tifwi.cu     -o tifwi     -lm
nvcc -O3 -arch=sm_89 -use_fast_math ti_4Hz.cu    -o ti_4Hz    -lm
nvcc -O3 -arch=sm_89 -use_fast_math tifwi_4Hz.cu -o tifwi_4Hz -lm

# Overthrust
cd ../overthrust
nvcc -O3 -arch=sm_89 -use_fast_math ti.cu        -o ti        -lm
nvcc -O3 -arch=sm_89 -use_fast_math tifwi.cu     -o tifwi     -lm
nvcc -O3 -arch=sm_89 -use_fast_math ti_5Hz.cu    -o ti_5Hz    -lm
nvcc -O3 -arch=sm_89 -use_fast_math tifwi_5Hz.cu -o tifwi_5Hz -lm
```

`sm_89` targets Ada Lovelace GPUs such as the RTX 4090D used for testing. Replace it with the compute capability of your GPU (e.g. `sm_80` for A100, `sm_86` for RTX 30-series).

## Quick start

```bash
# Marmousi-II, full bandwidth (from marmousi/)
./ti           # writes output/vp_inv_final.bin
./tifwi        # writes output2/vp_inv_final.bin

# Marmousi-II, below 4 Hz removed (from marmousi/)
./ti_4Hz       # writes output_4Hz/vp_inv_final.bin
./tifwi_4Hz    # writes output_tifwi_4Hz/vp_inv_final.bin

# Overthrust (from overthrust/)
./ti           # writes output/vp_inv_final.bin
./tifwi        # writes output_full/vp_inv_final.bin
./ti_5Hz       # writes output_5Hz/vp_inv_final.bin
./tifwi_5Hz    # writes output_tifwi_5Hz/vp_inv_final.bin
```

Start each `tifwi*` program only after the matching `ti*` program has finished. Main settings of step 1: 10 Hz Ricker wavelet, 6 Kaiser-windowed integration passes (β = 6.0), 50 iterations; the window has 141 samples at 1 ms for Marmousi-II and 177 samples at 0.8 ms for Overthrust, i.e. about 140 ms in both cases. Step 2 runs three stages with 10, 20 and 30 Hz Ricker wavelets, 50 iterations each, without integration. Full parameter lists are in the [User Guide](docs/USER_GUIDE.md).

To view the results, see [Reading and plotting the results](docs/TUTORIAL.md#1-reading-and-plotting-the-results).

## Data availability

The velocity models of the Marmousi-II and Overthrust examples are provided in `marmousi/model_bin/` and `overthrust/model_bin/`, and the programs generate the synthetic seismic data from them.

The field seismic data used in Section 4 of the manuscript are subject to data confidentiality regulations and sharing restrictions and are not publicly available.

## License

This code is released under the MIT License, see `LICENSE`.

## Citation

If you use this code, please cite the manuscript above.

## Contact

- Shengqi Yu: yushengqi@hrbeu.edu.cn
- Zhiliang Qin: qin_zhiliang@126.com
