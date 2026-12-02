Diabetic Retinopathy Screening from Retinal Fundus Images
Final project report, Computer Vision, Master in Artificial Intelligence
Faculty of Sciences Semlalia, Cadi Ayyad University
Authors: Mohamed Amine Fourkani, Mohamed Amine
Supervisor: Pr. Issam Qaffou

Contents
  report/report.pdf                    final report (22 pages)
  report/source/                       LaTeX source (main.tex + figures; pdfLaTeX + BibTeX, or Overleaf)
  code/01_data_preparation.ipynb       data exploration, duplicate detection, 70/15/15 split
  code/02_model_training.ipynb         preprocessing, EfficientNet-B0 / ResNet-50 / DenseNet-121, MLflow tracking
  code/03_results_analysis.ipynb       bootstrap intervals, referral rule, error analysis, Grad-CAM
  code/04_baselines.ipynb              majority class, hand-crafted features + LR/SVM, small CNN from scratch
  code/dr_lib.py                       shared image preprocessing module (also written by notebook 02)

The notebooks were run on Kaggle (NVIDIA T4 GPU) and are saved with their outputs.
To re-run them: add the Kaggle competition "APTOS 2019 Blindness Detection" as input and
run the notebooks in order; each one uses the output of the previous ones (report, Appendix C).
