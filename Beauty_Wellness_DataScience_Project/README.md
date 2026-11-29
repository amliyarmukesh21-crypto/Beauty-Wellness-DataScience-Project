# Beauty & Wellness Product Recommendation System

A beginner-friendly Data Science project that recommends similar beauty and wellness catalogue products using **TF-IDF** and **Cosine Similarity**.

## Important dataset note
`data/beauty_wellness_products_demo.csv` is a small **synthetic demonstration dataset** created for testing the code. It is not real customer data, does not represent a real brand catalogue, and must not be described as an actual market dataset in your internship submission.

For a final research submission, replace or supplement it with a publicly available dataset whose licence and terms permit your intended academic use. Record the dataset title, source URL, licence/terms and access date in your report. Do not scrape websites without permission.

## Project structure

```text
Beauty_Wellness_DataScience_Project/
├── data/
│   └── beauty_wellness_products_demo.csv
├── outputs/                     # generated charts/recommendations
├── src/
│   ├── analyze_data.py
│   └── recommend.py
├── requirements.txt
└── README.md
```

## What the project does
1. Loads the product CSV.
2. Checks missing values, duplicate IDs and category counts.
3. Creates a combined text profile from product name, category, description and attributes.
4. Converts text to TF-IDF vectors.
5. Computes cosine similarity between products.
6. Prints the top 5 similar products for a selected product.
7. Saves basic exploratory charts to `outputs/`.

## Algorithms
- **TF-IDF (Term Frequency–Inverse Document Frequency):** converts product text into numerical feature vectors, giving more weight to terms that are informative within the catalogue.
- **Cosine Similarity:** measures similarity between two TF-IDF vectors. A higher score means their text profiles are more alike; it does not mean products are equally effective or suitable for a person.

## Setup (Windows)
Open Command Prompt in this project folder and run:

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the project

```bash
python src/analyze_data.py
python src/recommend.py --product_id P001 --top_n 5
```

To search by a product name instead:

```bash
python src/recommend.py --product_name "Vitamin C Brightening Serum" --top_n 5
```

## Run on Google Colab
1. Upload the project ZIP to Google Drive and extract it, or upload the CSV and Python files.
2. Install packages with `!pip install -r requirements.txt`.
3. Run `!python src/analyze_data.py`.
4. Run `!python src/recommend.py --product_id P001 --top_n 5`.

## GitHub upload
1. Sign in to GitHub and create a **Public** repository named `beauty-wellness-product-recommendation`.
2. Upload the contents of this project folder (not the ZIP file itself).
3. Ensure `README.md`, `requirements.txt`, `data/`, and `src/` are visible.
4. Copy the repository URL, for example `https://github.com/YOUR-USERNAME/beauty-wellness-product-recommendation`.
5. Paste your actual URL into the Yuva Intern GitHub project URL field.

## Limitations and responsible use
- The demo dataset is small and synthetic; results are only for demonstrating that the program runs.
- The model is content-based. It does not learn from actual user purchase history.
- It does not diagnose skin/hair conditions, prescribe products, or make medical/effectiveness guarantees.
- Do not add sensitive personal data. Respect dataset licences, privacy and website terms.
- Do not claim model accuracy or business impact until you have tested on a suitable real dataset and documented the method.

## Suggested next steps for the final internship version
- Select a real, permitted dataset and document its source.
- Perform EDA on the selected dataset and include actual charts.
- Compare the content-based recommendations with a simple category-based baseline.
- Evaluate with Precision@K / Recall@K / NDCG@K only if suitable relevance labels or interaction data exist. Otherwise conduct and document a small human relevance review.
## Week 2 - Real Dataset Analysis

### Dataset Information
- Dataset: Sephora Products and Skincare
- Source: Kaggle
- Total Records: 8494
- Total Columns: 27
- Duplicate Records: 0

### Work Completed
- Real dataset collection
- Dataset loading using Pandas
- Missing values analysis
- Duplicate records detection
- Statistical summary
- Initial exploratory data analysis

### Run Week 2 Analysis

python src/week2_analysis.py

### Next Steps
- Data cleaning
- Data visualization
- Recommendation model improvement


## Week 3 - Data Cleaning and Preprocessing

### Objective
Develop a data cleaning and preprocessing pipeline for the Beauty and Wellness Product Recommendation System.

### Tools and Technologies
- Python
- Pandas
- VS Code
- GitHub

### Work Completed
- Raw dataset loading and inspection
- Missing value handling using median and text replacement
- Duplicate row checking
- Data standardization
- Outlier detection using IQR
- Min-Max normalization
- Cleaned dataset generation

### Results
- Total Products: 8494
- Original Columns: 27
- Remaining Duplicate Rows: 0
- Detected Price Outliers: 845
- Lower IQR Limit: -24.5
- Upper IQR Limit: 107.5
- Normalized Features: 4
- Normalization Range: 0 to 1

### Data Quality Notes
Price outliers were flagged instead of deleted.
Optional missing price values were retained to avoid introducing incorrect information.

### Week 3 Files
- src/week3_preprocessing.py
- outputs/cleaned_product_info.csv

### How to Run
```bash
python src/week3_preprocessing.py
```

### Conclusion
The preprocessing pipeline was successfully executed and the cleaned dataset was generated for further analysis and recommendation system development.

### Developed By
Mukesh Amaliyar

Dr. A.P.J. Abdul Kalam UIT, Jhabua, MP

### Status
Week 3 - Completed

## Week 4: Exploratory Data Analysis and Feature Engineering

### Objective
To analyze the preprocessed beauty and wellness dataset, identify patterns, and create useful features for future recommendation models.

### Tasks Completed
- Statistical and descriptive analysis
- Product category analysis
- Price and rating distribution analysis
- Price versus rating analysis
- Correlation analysis and heatmap
- Feature engineering
- Exporting the final dataset

### Key Findings
- Total products: 8494
- Average product price: $51.66
- Average product rating: 4.20
- Largest product category: Skincare
- Reviews and loves count correlation: 0.685
- Final dataset shape: 8494 rows and 50 columns

### Feature Engineering
- Popularity score
- Price category
- Log transformation of reviews
- Log transformation of loves count

These features may improve future product recommendations and analytical insights. Model performance improvement is yet to be evaluated.

### Generated Outputs
- week4_category_analysis.png
- week4_correlation_heatmap.png
- week4_price_distribution.png
- week4_price_vs_rating.png
- week4_rating_distribution.png
- week4_feature_engineered.csv

### Python Script
src/week4_eda.py

### Status
Week 4 implementation completed successfully.
## Week 5 - Predictive Modeling

### Models Implemented
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Tasks Completed
- Feature selection
- Train-test split (80:20)
- Model training and evaluation
- RMSE, MAE and R2 Score comparison
- Cross-validation
- Model performance visualization

### Results
Random Forest achieved the highest test R2 score of 0.5344.
Linear Regression achieved the highest mean cross-validation R2 score of 0.4573.

### Status
Week 5 Predictive Modeling Completed.
## Week 6 - Model Evaluation and Business Insights

### Tasks Completed
- Model Performance Evaluation
- Actual vs Predicted Analysis
- Residual Error Analysis
- Training vs Testing Comparison
- 5-Fold Cross Validation
- Business Recommendations

### Final Model Results

| Model | Testing R2 | Cross Validation R2 |
|---|---|---|
| Linear Regression | 0.527355 | 0.457316 |
| Decision Tree | -0.213588 | -0.180400 |
| Random Forest | 0.525558 | 0.348090 |

### Final Model Selection
Linear Regression was selected based on its
testing and cross-validation performance.

### Potential Business Applications
- Product Popularity Prediction
- Customer Engagement Analysis
- Product Recommendation Improvement
- Marketing Strategy Optimization
- Inventory Planning

### Project Status
Week 6 Model Evaluation Completed.
All six weeks of project development completed.
