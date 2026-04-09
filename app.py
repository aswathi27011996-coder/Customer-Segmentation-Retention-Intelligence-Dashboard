import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
import os
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RetailIQ — Customer Segmentation Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F8FAFB; }
    .metric-card {
        background: white; border-radius: 12px; padding: 18px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #028090;
        margin-bottom: 12px;
    }
    .metric-value { font-size: 28px; font-weight: 700; color: #028090; margin: 0; }
    .metric-label { font-size: 13px; color: #666; margin: 0; }
    .segment-badge {
        display: inline-block; padding: 4px 12px; border-radius: 20px;
        font-weight: 600; font-size: 13px;
    }
    .stSelectbox label { font-weight: 600; color: #065A82; }
    h1 { color: #065A82; }
    h2 { color: #028090; }
    .insight-box {
        background: #E8F5F7; border-left: 4px solid #028090;
        padding: 12px 16px; border-radius: 0 8px 8px 0;
        margin: 8px 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD & PROCESS DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_and_process_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # root of app.py
    file_path = os.path.join(BASE_DIR, "store_sales_data (2).csv")

    if not os.path.exists(file_path):
        st.error(f"CSV file not found at: {file_path}")
        st.stop()

    df = pd.read_csv(file_path)

    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])
    df['Order_Year'] = df['Order Date'].dt.year
    df['Order_Month'] = df['Order Date'].dt.month
    df['Profit_Margin_%'] = (df['Profit'] / df['Sales'] * 100).round(2)

    REFERENCE_DATE = df['Order Date'].max() + pd.Timedelta(days=1)

    rfm = df.groupby('Customer ID').agg(
        Recency=('Order Date', lambda x: (REFERENCE_DATE - x.max()).days),
        Frequency=('Order ID', 'count'),
        Monetary=('Sales', 'sum'),
        Region=('Region', 'first'),
        City_Type=('City Type', 'first'),
        Segment=('Segment', 'first'),
        State=('State', 'first'),
        Avg_Discount=('Discount', 'mean'),
        Avg_Profit_Margin=('Profit_Margin_%', 'mean'),
        Fav_Category=('Category of Goods', lambda x: x.mode()[0])
    ).reset_index()

    rfm['R_Score'] = pd.qcut(rfm['Recency'], q=5, labels=[5,4,3,2,1]).astype(int)
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5]).astype(int)
    rfm['M_Score'] = pd.qcut(rfm['Monetary'], q=5, labels=[1,2,3,4,5]).astype(int)
    rfm['RFM_Total'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']

    def label_segment(row):
        r, f, m = row['R_Score'], row['F_Score'], row['M_Score']
        total = r + f + m
        if total >= 12: return 'Champions'
        elif r >= 4 and f >= 3: return 'Loyal Customers'
        elif r <= 2 and f >= 3: return 'At-Risk Customers'
        elif r <= 2 and f <= 2: return 'Lost Customers'
        else: return 'Potential Loyalists'

    rfm['Segment_Label'] = rfm.apply(label_segment, axis=1)

    return df, rfm

df, rfm = load_and_process_data()

SEG_COLORS = {
    'Champions': '#02C39A',
    'Loyal Customers': '#028090',
    'Potential Loyalists': '#F9A825',
    'At-Risk Customers': '#F96167',
    'Lost Customers': '#6D2E46'
}

# ─────────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://via.placeholder.com/200x60/028090/FFFFFF?text=RetailIQ", width=200)
    st.markdown("### 🎛️ Filters")

    region_opts = ['All'] + sorted(rfm['Region'].unique().tolist())
    sel_region = st.selectbox('📍 Region', region_opts)

    city_opts = ['All'] + sorted(rfm['City_Type'].unique().tolist())
    sel_city = st.selectbox('🏙️ City Type', city_opts)

    seg_opts = ['All'] + sorted(rfm['Segment_Label'].unique().tolist())
    sel_seg = st.selectbox('👥 Customer Segment', seg_opts)

    year_opts = ['All'] + sorted(df['Order_Year'].unique().tolist())
    sel_year = st.selectbox('📅 Year', year_opts)

    st.markdown("---")
    st.markdown("**📊 About This Dashboard**")
    st.markdown("RFM-based customer segmentation for Indian retail. Built for IIT Roorkee PGCP DSAI Capstone Project.")

# ─────────────────────────────────────────────
# APPLY FILTERS
# ─────────────────────────────────────────────
rfm_f = rfm.copy()
df_f = df.copy()

if sel_region != 'All':
    rfm_f = rfm_f[rfm_f['Region'] == sel_region]
    df_f = df_f[df_f['Region'] == sel_region]
if sel_city != 'All':
    rfm_f = rfm_f[rfm_f['City_Type'] == sel_city]
    df_f = df_f[df_f['City Type'] == sel_city]
if sel_seg != 'All':
    rfm_f = rfm_f[rfm_f['Segment_Label'] == sel_seg]
if sel_year != 'All':
    df_f = df_f[df_f['Order_Year'] == int(sel_year)]

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("# 🛒 RetailIQ — Customer Segmentation Dashboard")
st.markdown("**Indian Retail | RFM Analysis | 100,000 Customers | 2019–2023**")
st.markdown("---")

# ─────────────────────────────────────────────
# KPI METRICS ROW
# ─────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
total_customers = len(rfm_f)
total_revenue = rfm_f['Monetary'].sum()
avg_order_val = rfm_f['Monetary'].mean()
at_risk_count = len(rfm_f[rfm_f['Segment_Label'] == 'At-Risk Customers'])
champ_count = len(rfm_f[rfm_f['Segment_Label'] == 'Champions'])

with c1:
    st.markdown(f"""<div class="metric-card"><p class="metric-value">{total_customers:,}</p><p class="metric-label">Total Customers</p></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="metric-card"><p class="metric-value">₹{total_revenue/1e6:.1f}M</p><p class="metric-label">Total Revenue</p></div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="metric-card"><p class="metric-value">₹{avg_order_val:,.0f}</p><p class="metric-label">Avg Customer Value</p></div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="metric-card" style="border-left-color:#F96167"><p class="metric-value" style="color:#F96167">{at_risk_count:,}</p><p class="metric-label">⚠️ At-Risk Customers</p></div>""", unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="metric-card" style="border-left-color:#02C39A"><p class="metric-value" style="color:#02C39A">{champ_count:,}</p><p class="metric-label">🏆 Champions</p></div>""", unsafe_allow_html=True)

st.markdown("")

# ─────────────────────────────────────────────
# ROW 1: SEGMENT CHARTS
# ─────────────────────────────────────────────
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("👥 Customer Segments — Revenue Share")
    seg_rev = rfm_f.groupby('Segment_Label').agg(
        Customers=('Customer ID','count'),
        Revenue=('Monetary','sum')
    ).reset_index()
    fig = px.pie(seg_rev, values='Revenue', names='Segment_Label',
                  color='Segment_Label', color_discrete_map=SEG_COLORS,
                  hole=0.45)
    fig.update_traces(textposition='outside', textinfo='label+percent')
    fig.update_layout(height=380, showlegend=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("📊 Segment Size vs Revenue")
    seg_summary = rfm_f.groupby('Segment_Label').agg(
        Customers=('Customer ID','count'),
        Revenue=('Monetary','sum'),
        Avg_Revenue=('Monetary','mean')
    ).reset_index().sort_values('Revenue', ascending=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        y=seg_summary['Segment_Label'], x=seg_summary['Revenue']/1e3,
        orientation='h', name='Revenue (₹K)',
        marker_color=[SEG_COLORS.get(s, '#ccc') for s in seg_summary['Segment_Label']],
        text=[f"₹{v/1e3:.0f}K" for v in seg_summary['Revenue']],
        textposition='outside'
    ))
    fig2.update_layout(height=380, xaxis_title='Revenue (₹ Thousands)',
                        showlegend=False, margin=dict(t=20, b=20))
    st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
# ROW 2: REGIONAL & YEARLY
# ─────────────────────────────────────────────
col3, col4 = st.columns([1, 1])

with col3:
    st.subheader("🗺️ Revenue by Region & City Type")
    region_city = df_f.groupby(['Region', 'City Type']).agg(Revenue=('Sales','sum')).reset_index()
    fig3 = px.treemap(region_city, path=['Region', 'City Type'], values='Revenue',
                       color='Revenue', color_continuous_scale='Teal')
    fig3.update_layout(height=380, margin=dict(t=20, b=20))
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("📈 Yearly Revenue Trend")
    yearly = df_f.groupby('Order_Year').agg(
        Revenue=('Sales','sum'),
        Profit=('Profit','sum')
    ).reset_index()
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=yearly['Order_Year'], y=yearly['Revenue']/1e6,
                               mode='lines+markers+text', name='Revenue',
                               line=dict(color='#028090', width=3),
                               text=[f"₹{v:.1f}M" for v in yearly['Revenue']/1e6],
                               textposition='top center',
                               marker=dict(size=10)))
    fig4.add_trace(go.Scatter(x=yearly['Order_Year'], y=yearly['Profit']/1e6,
                               mode='lines+markers', name='Profit',
                               line=dict(color='#F96167', width=2, dash='dot'),
                               marker=dict(size=8)))
    fig4.update_layout(height=380, xaxis_title='Year', yaxis_title='₹ Millions',
                        margin=dict(t=20, b=20), legend=dict(x=0, y=1))
    st.plotly_chart(fig4, use_container_width=True)

# ─────────────────────────────────────────────
# ROW 3: RFM 3D + CATEGORY
# ─────────────────────────────────────────────
col5, col6 = st.columns([1.2, 0.8])

with col5:
    st.subheader("🔮 RFM 3D Segment Map")
    sample = rfm_f.sample(min(3000, len(rfm_f)), random_state=42)
    fig5 = px.scatter_3d(sample, x='Recency', y='Frequency', z='Monetary',
                          color='Segment_Label', color_discrete_map=SEG_COLORS,
                          opacity=0.65, size_max=5,
                          labels={'Recency':'Recency (days)','Frequency':'Orders','Monetary':'Revenue (₹)'})
    fig5.update_layout(height=420, margin=dict(t=20, b=0),
                        legend=dict(title='Segment', x=0, y=1))
    st.plotly_chart(fig5, use_container_width=True)

with col6:
    st.subheader("🏷️ Category Performance")
    cat = df_f.groupby('Category of Goods').agg(
        Revenue=('Sales','sum'),
        Profit_Margin=('Profit_Margin_%' if 'Profit_Margin_%' in df_f.columns else 'Profit','mean')
    ).reset_index().sort_values('Revenue', ascending=True)

    fig6 = px.bar(cat, y='Category of Goods', x='Revenue',
                   orientation='h', color='Revenue',
                   color_continuous_scale='Teal',
                   text=[f"₹{v/1e3:.0f}K" for v in cat['Revenue']])
    fig6.update_traces(textposition='outside')
    fig6.update_layout(height=420, showlegend=False,
                        xaxis_title='Revenue (₹)', margin=dict(t=20, b=0))
    st.plotly_chart(fig6, use_container_width=True)

# ─────────────────────────────────────────────
# RETENTION STRATEGY PANEL
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("🎯 Retention Strategy Playbook")

strategies = {
    'Champions': ('🏆', '#02C39A', 'Reward & Delight', 'VIP loyalty rewards, early product access, referral programs. Do NOT offer discounts — they don\'t need them.'),
    'Loyal Customers': ('💙', '#028090', 'Upsell & Retain', 'Offer membership tier upgrades. Recommend premium categories. Personalized product bundles via email + SMS.'),
    'Potential Loyalists': ('🌱', '#F9A825', 'Enroll in Loyalty', 'Invite to loyalty program. Offer first-time membership discount. Push notifications with curated offers.'),
    'At-Risk Customers': ('⚠️', '#F96167', 'Win-Back Campaign', 'Send 15–20% re-engagement discount. WhatsApp + email. Include re-engagement survey to understand churn reason.'),
    'Lost Customers': ('❌', '#6D2E46', 'Last-Chance Offer', 'One final 25%+ reactivation campaign via email only. If no response, pause spend on this group.'),
}

cols = st.columns(5)
for i, (seg, (icon, color, action, desc)) in enumerate(strategies.items()):
    with cols[i]:
        count = len(rfm_f[rfm_f['Segment_Label'] == seg])
        revenue = rfm_f[rfm_f['Segment_Label'] == seg]['Monetary'].sum()
        st.markdown(f"""
        <div style="background:white; border-radius:10px; padding:14px; border-top:4px solid {color}; 
                    box-shadow:0 2px 6px rgba(0,0,0,0.08); height:220px;">
            <div style="font-size:22px">{icon}</div>
            <div style="font-weight:700; color:{color}; font-size:14px; margin:4px 0">{seg}</div>
            <div style="font-size:12px; color:#666">{count:,} customers</div>
            <div style="font-size:12px; color:#666; margin-bottom:8px">₹{revenue/1e3:.0f}K revenue</div>
            <div style="background:{color}; color:white; padding:3px 8px; border-radius:12px; 
                        font-size:11px; font-weight:600; display:inline-block; margin-bottom:6px">{action}</div>
            <div style="font-size:11px; color:#555; line-height:1.4">{desc[:100]}...</div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA TABLE WITH DOWNLOAD
# ─────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Customer Segment Data")

col_a, col_b = st.columns([3, 1])
with col_b:
    dl_seg = st.selectbox('Filter for download:', ['All'] + list(SEG_COLORS.keys()))

display_df = rfm_f.copy()
if dl_seg != 'All':
    display_df = display_df[display_df['Segment_Label'] == dl_seg]

show_cols = ['Customer ID', 'Region', 'City_Type', 'State', 'Segment_Label',
             'Recency', 'Frequency', 'Monetary', 'R_Score', 'F_Score', 'M_Score', 'Fav_Category']
st.dataframe(display_df[show_cols].sort_values('Monetary', ascending=False).head(500),
             use_container_width=True, height=300)

csv_data = display_df[show_cols].to_csv(index=False)
st.download_button("⬇️ Download Customer Segments CSV",
                    data=csv_data,
                    file_name=f"rfm_segments_{dl_seg.replace(' ','_')}.csv",
                    mime='text/csv')

st.markdown("---")
st.markdown("*IIT Roorkee PGCP DSAI — Capstone Project | Customer Segmentation & Retention Dashboard | 2025*")
