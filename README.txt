================================================================================
  CUSTOMER SEGMENTATION & RETENTION INTELLIGENCE DASHBOARD
================================================================================

PROJECT TITLE  : Customer Segmentation & Retention Intelligence Dashboard
                 for Indian Retail using RFM Analysis
DATASET        : Indian Store Data (Kaggle) — 100,000 rows, 2019–2023
TOOLS          : Python, Pandas, Scikit-learn, Plotly, Streamlit

================================================================================
  FOLDER STRUCTURE
================================================================================

capstone_project/
│
├── README.txt                       ← This file
├── Executive_Summary.docx           ← 1-2 page executive summary
├── Capstone_Presentation.pptx       ← 10-slide business presentation
│
├── code/
│   ├── rfm_capstone.ipynb           ← Main Jupyter Notebook (full analysis)
│   ├── app.py                       ← Streamlit web app
│   ├── requirements.txt             ← Python dependencies
│   │
│   ├── data/
│   │   ├── store_sales_data.csv     ← Main dataset (or see data_link.txt)
│   │   └── data_link.txt            ← Kaggle dataset URL (if file >100MB)
│   │
│   └── outputs/
│       ├── rfm_segments.csv         ← Exported customer segments
│       ├── yearly_trend.png
│       ├── category_analysis.png
│       ├── rfm_distribution.png
│       ├── optimal_k.png
│       ├── region_treemap.html
│       ├── segment_analysis.html
│       ├── rfm_3d_scatter.html
│       ├── discount_profit.html
│       └── tier_segment_sunburst.html

================================================================================
  HOW TO RUN THE JUPYTER NOTEBOOK
================================================================================

1. Install dependencies:
   pip install pandas numpy matplotlib seaborn plotly scikit-learn nbformat

2. Place dataset:
   Copy store_sales_data.csv into the code/data/ folder

3. Create outputs folder:
   mkdir code/outputs

4. Open notebook:
   jupyter notebook code/rfm_capstone.ipynb

5. Run all cells (Cell → Run All)

================================================================================
  HOW TO RUN THE WEB APP
================================================================================

1. Install Streamlit:
   pip install streamlit plotly pandas scikit-learn

2. Navigate to code folder:
   cd code/

3. Ensure dataset is at:
   data/store_sales_data.csv

4. Run the app:
   streamlit run app.py

5. Open browser:
   http://localhost:8501

================================================================================
  HOW TO DEPLOY ON STREAMLIT CLOUD (FREE)
================================================================================

1. Push the code/ folder to a GitHub repository
2. Go to https://streamlit.io/cloud
3. Connect your GitHub account
4. Select the repository → set app.py as the main file
5. Click Deploy — your app will be live in 2-3 minutes!
6. Share the public URL in your executive summary

================================================================================
  DATASET SOURCE
================================================================================

Name    : Indian Store Data
Source  : https://www.kaggle.com/datasets/abuhumzakhan/store-data
License : Public (Kaggle)
Rows    : 100,000
Columns : 25
Period  : 2019–2023
Currency: Indian Rupees (₹)

================================================================================
  PROJECT PHASES COMPLETED
================================================================================

Phase 1 ✅  Topic chosen, dataset confirmed, topic booked in Google Sheet
Phase 2 ✅  Preliminary EDA — data loaded, cleaned, explored
Phase 3 ✅  RFM Analysis + K-Means Clustering + Business Insights
Phase 4 ✅  Pipeline automated, visualizations polished
Phase 5 ✅  Executive Summary + Presentation prepared
Phase 6 ✅  All deliverables packaged — ready for submission

================================================================================
================================================================================

