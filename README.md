
# PROMPT: PRedictive Optimized Modular Parallel Transformers for Generalizable Battery Health Diagnostics in Electric Vehicles

This repository contains experimental results, data files, and associated analysis and visualization scripts for the proposed PROMPT framework.

## Project description

PROMPT is a battery health diagnostic framework developed for capacity estimation across different battery chemistries and real-world operating conditions.

This repository provides:

- Model prediction results on laboratory and real-world EV datasets.
- Capacity estimation results for LFP, NCM, and NCA batteries.
- Capacity estimation results under different initial training ratios.
- Comparative results involving baseline models and transfer learning.
- Statistical analysis and visualization of battery capacity estimation results.

## Repository structure and file descriptions

### 1. Data and comparative experiments

| File or directory | Description |
| --- | --- |
| `data/` | Data files associated with the experimental results. |
| `baseline/` | Files associated with comparative experiments involving baseline models. |
| `transfer_learning_comparison/` | Files associated with comparative evaluations of transfer learning strategies. |

### 2. Laboratory battery capacity estimation

| File | Description |
| --- | --- |
| `LFPdata_capacity_estimation.py` | Visualizes the measured and estimated capacity trajectories, residual-based error bands, and capacity density distributions of LFP cells. |
| `NCMdata_capacity_estimation_1.py` | Visualizes capacity estimation results and estimation errors for the first selected group of NCM cells. |
| `NCMdata_capacity_estimation_2.py` | Visualizes capacity estimation results and estimation errors for the second selected group of NCM cells. |
| `NCMdata_capacity_estimation_3.py` | Visualizes capacity estimation results and estimation errors for the third selected group of NCM cells. |
| `NCMdata_capacity_estimation_4.py` | Visualizes capacity estimation results and estimation errors for the fourth selected group of NCM cells. |
| `NCAdata_capacity_estimation_1.py` | Visualizes capacity estimation results and estimation errors for the first selected group of NCA cells. |
| `NCAdata_capacity_estimation_2.py` | Visualizes capacity estimation results and estimation errors for the second selected group of NCA cells. |

### 3. Real-world EV capacity estimation

| File | Description |
| --- | --- |
| `EV_capacity_estimation.py` | Generates scatter plots of reference and estimated battery capacities and visualizes vehicle-level estimation errors. |
| `EV_capacity_estimation_error.py` | Analyzes and visualizes the distributions of capacity estimation errors across individual vehicles using violin plots. |

### 4. Sensitivity analysis of initial training ratios

The following scripts visualize the capacity estimation results obtained under different initial training ratios on the real-world EV dataset.

| File | Description |
| --- | --- |
| `EV_train_10%.py` | Visualizes the estimation results obtained using an initial training ratio of 10%. |
| `EV_train_20%.py` | Visualizes the estimation results obtained using an initial training ratio of 20%. |
| `EV_train_30%.py` | Visualizes the estimation results obtained using an initial training ratio of 30%. |
| `EV_train_40%.py` | Visualizes the estimation results obtained using an initial training ratio of 40%. |
| `EV_train_50%.py` | Visualizes the estimation results obtained using an initial training ratio of 50%. |
| `EV_train_60%.py` | Visualizes the estimation results obtained using an initial training ratio of 60%. |
| `EV_train_70%.py` | Visualizes the estimation results obtained using an initial training ratio of 70%. |

The initial training ratio refers to the proportion of vehicles used for model training from scratch.

### 5. Documentation and configuration files

| File | Description |
| --- | --- |
| `README.md` | Provides an overview of the project, file descriptions, dependencies, and execution instructions. |
| `LICENSE` | Specifies the MIT license applicable to the released code. |
| `.gitignore` | Specifies files and directories excluded from Git version control. |

## Dependencies

Python 3.10 is recommended.

The main Python libraries required by the result analysis and visualization scripts include:

- NumPy
- Pandas
- Matplotlib
- SciPy
- Seaborn
- Scikit-learn

The required libraries can be installed using:

```bash
pip install numpy pandas matplotlib scipy seaborn scikit-learn
```

## Data input and output

### Input

The visualization scripts primarily use saved experimental results in Python pickle (`.pkl`) format, including reference capacity values, estimated capacity values, and associated battery or vehicle information.

Some scripts additionally require battery cycling information or charging-event records.

### Output

The scripts generate visualization results, including:

- Battery capacity estimation trajectories.
- Scatter plots of reference and estimated capacities.
- Capacity density distributions.
- Capacity estimation error distributions.
- Comparative results under different initial training ratios.

## Usage

1. Clone or download this repository.

```bash
git clone https://github.com/jyzhao-ucdavis/PROMPT-Battery-Health-Diagnostics-EV.git
```

2. Install the required Python libraries.

3. Prepare the corresponding experimental data and saved prediction results.

4. Update the data paths in the selected Python script according to the local file locations.

5. Run the corresponding script.

For example, to visualize the capacity estimation results of LFP cells:

```bash
python LFPdata_capacity_estimation.py
```

To visualize the capacity estimation results of real-world electric vehicles:

```bash
python EV_capacity_estimation.py
```

To analyze vehicle-level capacity estimation errors:

```bash
python EV_capacity_estimation_error.py
```

## Code availability

The currently released scripts support the analysis and visualization of the reported experimental results. The complete implementation of the core PROMPT model is not included in the current public release. For additional information regarding the method implementation, please contact the corresponding author.

## License

The released code is distributed under the MIT License. Please refer to the LICENSE file for details.

## Contact

For questions, please contact:

**Jingyuan Zhao**

University of California, Davis

Email: jyzhao@ucdavis.edu


