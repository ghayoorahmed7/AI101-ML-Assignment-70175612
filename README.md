# AI101-ML-Assignment-70175612

**Course:** AI-101 Introduction to Artificial Intelligence, The University of Lahore (Fall 2026)
**Instructor:** Dr. Muhammad Awais

| Name | Roll No. | Section |
|---|---|---|
| Ghayoor Ahmed | 70175612 | C |

## Tasks attempted (one per pool)

| Pool | Task | Notebook | Report |
|---|---|---|---|
| A (numerical) | A2: Concrete Strength | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [70175612_A2_Report.pdf](A2_Concrete_Strength/report/70175612_A2_Report.pdf) |
| B (numerical + text) | B3: Clothing Reviews | [B3_notebook.ipynb](B3_Clothing_Reviews/B3_notebook.ipynb) | [70175612_B3_Report.pdf](B3_Clothing_Reviews/report/70175612_B3_Report.pdf) |
| C (sequence-to-sequence) | C3: Image Captioning | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [70175612_C3_Report.pdf](C3_Image_Captioning/report/70175612_C3_Report.pdf) |

No bonus tasks were attempted.

## How to run
1. Python 3.13. Install the packages with `pip install -r requirements.txt`. Task C3 also needs `torch`, `torchvision` and `nltk`.
2. Download each dataset as described in `<task folder>/data/README.md`. Datasets are not stored in this repository.
3. Open a notebook from inside its own task folder and run it from top to bottom. For C3, first run `python extract_features.py resnet50` and `python extract_features.py efficientnet_b0` from the `C3_Image_Captioning` folder.
4. The random seed is 42 in all tasks.

## AI use
See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).
