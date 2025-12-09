# Airbnb Price Prediction Bakeoff: XGBoost vs. Neural Networks

## 1. Project Overview & Objectives
This project performs a comprehensive, stratified analysis of Airbnb listing prices across 12 U.S. cities to determine which machine learning approach—**XGBoost** (Gradient Boosting) or **Deep Neural Networks** (DNN)—is superior for price prediction.  The study mimics real-world data science challenges by testing model robustness across three distinct market tiers: Big, Medium, and Small cities.

**Objectives:**
*  **Stratified Comparison:** Evaluate XGBoost vs. Neural Network performance across different market sizes.
*  **Generalization Analysis:** Test how well models trained on one market tier (e.g., Big Cities) predict prices in a different tier (e.g., Small Cities).
*  **Architecture Optimization:** Compare a baseline Neural Network against a deeper architecture with regularization to improve performance on smaller datasets.

---

## 2. Instructions to Run the Code
To reproduce this analysis:

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/karthik-vi/AirbnbMarketAnalysis.git
    ```
2.  **Install Requirements:**
     Ensure you have Python 3.x installed along with the following libraries:
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost tensorflow
    ```
3.  **Prepare Data:**
    *  Download the `listings.csv.gz` files for all 12 cities from [Inside Airbnb](http://insideairbnb.com/get-the-data.html) and extract `listings.csv` from each of them and rename them with city names as seen in `data/` folder for ease of use.
    * Place all CSV files in the root directory of the project.
4.  **Run the Analysis:**
    * Open the Jupyter Notebook/Colab file.
    * Hit `Run-all` that executes all cells in order. The notebook contains the full pipeline: Data Loading $\rightarrow$ Feature Engineering $\rightarrow$ Model Training

---

## 3. Data Sources & Stratification
The dataset comprises listings from 12 cities, categorized by market size.  The table below details the exact data snapshot used for each city.

| City | Tier | Data Month | Listings Count |
| :--- | :--- | :--- | :--- |
| **New York City, NY** | Big | Oct 2025 | 21,328 |
| **Los Angeles, CA** | Big | Sep 2025 | 36,819 |
| **Chicago, IL** | Big | Jun 2025 | 7,681 |
| **San Francisco, CA** | Big | Sep 2025 | 5,795 |
| **Austin, TX** | Medium | Jun 2025 | 10,708 |
| **Seattle, WA** | Medium | Sep 2025 | 6,221 |
| **Denver, CO** | Medium | Sep 2025 | 4,301 |
| **Portland, OR** | Medium | Sep 2025 | 3,798 |
| **Columbus, OH** | Small | Sep 2025 | 2,694 |
| **Asheville, NC** | Small | Jun 2025 | 2,536 |
| **Santa Cruz, CA** | Small | Jun 2025 | 1,554 |
| **Salem, OR** | Small | Sep 2025 | 279 |

---

## 4. Major Findings: XGBoost vs. Neural Networks

### A. The "Bakeoff" Winner: XGBoost
In our composite tier analysis, **XGBoost consistently outperformed the Deep Neural Network** across all market sizes.
* **Small Markets:** XGBoost achieved an impressive $R^2 \approx 0.90$, significantly beating the Neural Network ($R^2 \approx 0.67$).
* **Big Markets:** While performance dropped for Big Cities due to higher variance, XGBoost ($R^2 \approx 0.77$) still held a robust lead over the Neural Network ($R^2 \approx 0.60$).

**Why?** Tabular data with mixed feature types (counts, binary, continuous) is often better handled by decision-tree ensembles like XGBoost, which are invariant to scaling and handle outliers well.

### B. Deep Architecture Improvement
Experimented with two Neural Network architectures. Our **Deep Architecture** (5 layers with Dropout) significantly outperformed the shallow baseline, particularly in the Small Tier ($R^2$ improved from ~0.50 to 0.67). This proves that deeper networks with regularization are essential for preventing overfitting on smaller datasets.

### C. Cross-Tier Generalization
The analysis revealed that market knowledge is not easily transferable:
* **Big $\rightarrow$ Medium:** Models trained on Big Cities generalized best to Medium Cities ($R^2 \approx 0.45$).
* **Small $\rightarrow$ Big:** Models trained on Small Cities struggled to predict Big City prices ($R^2 \approx 0.22$), likely due to the lack of exposure to high-end luxury listings common in major metros.


For a deeper overview of models, architectures and analysis, refer to the markdown cells documented in the python notebook.

---

## 5. Visualization of Results
The chart below illustrates the performance ($R^2$ Score) of XGBoost versus the Deep Neural Network across the three city tiers.

![Bakeoff Results: XGBoost vs Neural Network](images/BakeOff-visual.png)