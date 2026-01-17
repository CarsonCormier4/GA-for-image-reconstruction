# Evolving Mathematical Formulas to Reconstruct Images

COSC 3P71 – Introduction to Artificial Intelligence  
Brock University  

This repository contains the final project files for the COSC 3P71 Image Formula Generation project.  
The project implements a **genetic algorithm in Python** that evolves mathematical formulas to reconstruct images from pixel coordinates.

## Project Overview

This project explores evolutionary computation techniques to generate formulas that approximate input images.  
Key features include:  
- **Genetic Algorithm Implementation** – Python-based GA that evolves candidate formulas over multiple generations.  
- **Custom Fitness Metrics** – Uses MSE (Mean Squared Error), PSNR (Peak Signal-to-Noise Ratio), and SSIM (Structural Similarity Index) to evaluate reconstruction quality.  
- **Experimentation & Analysis** – Assesses algorithm performance across different parameter settings and tracks convergence trends.

## Getting Started

To run the project locally:  
1. Clone this repository.  
2. Ensure Python 3.x is installed.  
3. Install required packages (if any):  
    ```bash
    pip install -r requirements.txt
4. Run the main algorithm file with your input image:
    python main.py --input_image path/to/image.png
5. The program will generate mathematical formulas attempting to reconstruct the image and output evaluation metrics for each formula.

## How It Works
1. Initialization – The GA creates a population of random formulas.
2. Evaluation – Each formula is evaluated against the target image using fitness metrics.
3. Selection – High-performing formulas are selected for reproduction.
4. Crossover & Mutation – Formulas are combined and mutated to produce the next generation.
5. Iteration – Steps 2–4 repeat until a termination condition is reached (e.g., max generations or target fitness).

##Learn More
For additional details on algorithm design, fitness metrics, and analysis, see the report.pdf included in the repository.
