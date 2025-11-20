import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# --- Configuration & Styling ---
st.set_page_config(layout="wide", page_title="Tokyo Climate Analysis")

# Custom CSS for clean layout, cards, and soft theme
st.markdown("""
<style>
/* Main Content Styling */
.main-header {
    font-size: 2.5em;
    font-weight: 700;
    color: #4B4B4B;
    text-align: center;
    padding-bottom: 20px;
}
.stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
    font-size: 1.1em;
}

/* Card Styling with shadows and rounded corners */
div[data-testid="stVerticalBlock"] > div:has(div.card-box) {
    border: 1px solid #e0e0e0;
    border-radius: 10px;
    padding: 15px;
    box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
    margin-bottom: 20px;
    background-color: #f7f9fb; 
}
.card-box h3 {
    color: #3867d6; /* Blue heading */
    margin-top: 0;
}
.risk-low { color: green; font-weight: bold; }
.risk-moderate { color: orange; font-weight: bold; }
.risk-high { color: red; font-weight: bold; }

/* Contact Section Styling */
.contact-footer {
    padding-top: 20px;
    border-top: 2px solid #3867d6;
    margin-top: 40px;
    text-align: center;
}
.contact-footer h4 {
    color: #3867d6;
}
</style>
""", unsafe_allow_html=True)


# --- Data Loading and Processing ---
@st.cache_data
def load_and_process_data(file_path):
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        st.error(f"Error: The file was not found: {file_path}")
        return pd.DataFrame()

    # Column renaming based on common structure
    df.rename(columns={
        'date': 'Date', 
        'temp_max': 'Temp_Max', 
        'temp_min': 'Temp_Min', 
        'precipitation_mm': 'Precipitation_mm', 
        'humidity_percent': 'Humidity_percent'
    }, inplace=True)

    # Convert Date and Calculate necessary columns
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df.dropna(subset=['Date', 'Precipitation_mm', 'Temp_Max', 'Temp_Min'], inplace=True)
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Avg_Temp'] = (df['Temp_Max'] + df['Temp_Min']) / 2
    
    return df

# --- Analysis Functions ---

def calculate_climate_risk(df, years):
    """Simple calculation for a Climate Risk Index (0-10)"""
    yearly = df.groupby('Year').agg(
        total_precip=('Precipitation_mm', 'sum'),
        avg_temp=('Avg_Temp', 'mean'),
        std_temp=('Avg_Temp', 'std'),
        max_precip_day=('Precipitation_mm', 'max')
    ).reset_index()

    # 1. Variability Risk (Deviation of temperature)
    temp_risk = yearly['std_temp'].mean() * 3
    
    # 2. Extreme Event Risk (Count of very high rainfall years)
    long_term_avg_precip = yearly['total_precip'].mean()
    extreme_year_count = yearly[yearly['total_precip'] > long_term_avg_precip * 1.25].shape[0] # +25% rainfall
    precip_risk = extreme_year_count * 0.8
    
    # Total Index (Normalized to 0-10)
    risk_index = min(10, temp_risk + precip_risk)
    
    return risk_index

def generate_insights(yearly_data, risk_index):
    """Generates agriculture and planning recommendations"""
    insights = []
    slope, _ = np.polyfit(yearly_data['Year'] - yearly_data['Year'].min(), yearly_data['Total_Rainfall_mm'], 1) 

    # 1. Trend analysis
    if slope > 5:
        insights.append(f"Trend: Precipitation is **increasing** (+{slope:.1f} mm/year). Encourages planting water-intensive crops. Monitor for potential flooding.")
    elif slope < -5:
        insights.append(f"Trend: Precipitation is **decreasing** ({slope:.1f} mm/year). Requires preparation for irrigation or drought-resistant crops.")
    else:
        insights.append("Trend: Precipitation is relatively **stable**. Continue normal farming practices, but remain aware of temperature variability.")

    # 2. Temperature Anomaly
    avg_temp_10y = yearly_data['Avg_Temp'].mean()
    high_temp_years = yearly_data[yearly_data['Avg_Temp'] > avg_temp_10y + 1]['Year'].tolist()

    # --- Fizarana voakajy (Correction applied here) ---
    if high_temp_years:
        insights.append(f"Temperature: Years **{', '.join(map(str, high_temp_years))}** were significantly warmer. May require using heat-resistant crop varieties or shade netting.")
    # --- Farany ny fanitsiana ---
    
    # 3. Risk Gauge
    if risk_index > 7:
        insights.append("Climate Risk: Risk is **High**! A robust plan is needed for water management and protection against floods/heat waves.")
    elif risk_index > 4:
        insights.append("Climate Risk: Risk is **Moderate**. Adjust planting schedules and monitor precipitation variability closely.")
    else:
        insights.append("Climate Risk: Risk is **Low**. Stability is observed, but standard preventative measures are still necessary.")

    return insights

# --- Streamlit Layout ---

def main_app():
    # Load data
    df = load_and_process_data('tokyo_10_year_weather.csv') 
    if df.empty:
        st.stop()
    
    st.markdown("<p class='main-header'>🏢 Tokyo Climate Analysis & Agriculture Insights (10-Year)</p>", unsafe_allow_html=True)
    
    # Calculate main yearly data
    yearly_rainfall_data = df.groupby('Year').agg(
        Total_Rainfall_mm=('Precipitation_mm', 'sum'),
        Avg_Temp=('Avg_Temp', 'mean')
    ).reset_index()
    
    # Calculate Anomaly
    avg_rainfall_10y = yearly_rainfall_data['Total_Rainfall_mm'].mean()
    yearly_rainfall_data['Anomaly'] = yearly_rainfall_data['Total_Rainfall_mm'] - avg_rainfall_10y
    
    # Calculate Risk Index
    risk_index = calculate_climate_risk(df, len(yearly_rainfall_data))
    
    # --- TOP ROW: CARDS & GAUGE ---
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="card-box">
            <h3>💧 Average Precipitation</h3>
            <h2>{avg_rainfall_10y:,.0f} mm/year</h2>
            <p>10-year average ({df['Year'].min()}-{df['Year'].max()})</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        max_temp_overall = df['Temp_Max'].max()
        st.markdown(f"""
        <div class="card-box">
            <h3>🌡️ Max Recorded Temperature</h3>
            <h2>{max_temp_overall:.1f} °C</h2>
            <p>Recorded on {df.loc[df['Temp_Max'].idxmax(), 'Date'].strftime('%Y-%m-%d')}</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        risk_class = 'risk-high' if risk_index > 7 else ('risk-moderate' if risk_index > 4 else 'risk-low')
        risk_level = 'High' if risk_index > 7 else ('Moderate' if risk_index > 4 else 'Low')
        st.markdown(f"""
        <div class="card-box">
            <h3>⚠️ Climate Risk Index (0-10)</h3>
            <h2 class="{risk_class}">{risk_index:.1f} ({risk_level})</h2>
            <p>Assesses climate variability and extreme event risk.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # --- MAIN CHARTS (2-COLUMN LAYOUT) ---
    chart_col1, chart_col2 = st.columns(2)

    # 1. Rainfall Trend & Anomaly Chart (Column 1)
    with chart_col1:
        st.subheader("1. Annual Precipitation and Trend")
        fig, ax1 = plt.subplots(figsize=(10, 5))
        
        # Bar Chart for Total Rainfall
        colors = ['#3867d6' if a >= 0 else '#e55039' for a in yearly_rainfall_data['Anomaly']]
        ax1.bar(yearly_rainfall_data['Year'], yearly_rainfall_data['Total_Rainfall_mm'], color=colors, alpha=0.7)
        ax1.set_ylabel('Total Rainfall (mm)', color='#3867d6')
        ax1.tick_params(axis='y', labelcolor='#3867d6')
        
        # Line Chart for Trend
        ax2 = ax1.twinx()
        slope, intercept = np.polyfit(yearly_rainfall_data['Year'] - yearly_rainfall_data['Year'].min(), yearly_rainfall_data['Total_Rainfall_mm'], 1) 
        trend_line = intercept + slope * (yearly_rainfall_data['Year'] - yearly_rainfall_data['Year'].min())
        ax2.plot(yearly_rainfall_data['Year'], trend_line, color='black', linestyle='--', linewidth=2, label=f'Trend ({slope:.1f} mm/year)')
        ax2.set_ylabel('Trend Line', color='black')
        ax2.tick_params(axis='y', labelcolor='black')
        ax2.set_yticks([]) # Hide Y ticks for Trend
        
        ax1.set_xlabel("Year")
        ax1.set_xticks(yearly_rainfall_data['Year'])
        st.pyplot(fig) 
        
    # 2. Temperature Heatmap (Column 2)
    with chart_col2:
        st.subheader("2. Monthly Temperature Distribution (Heatmap)")
        
        # Prepare data for heatmap
        heatmap_data = df.groupby(['Month', 'Year'])['Avg_Temp'].mean().unstack(level=0)
        heatmap_data.columns = [
            'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'
        ]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Define custom colormap (Cool to Warm)
        colors = ["#3867d6", "white", "#e55039"] 
        cmap_name = 'CustomTempMap'
        cm = LinearSegmentedColormap.from_list(cmap_name, colors, N=256)
        
        sns.heatmap(heatmap_data, cmap=cm, annot=False, fmt=".1f", linewidths=.5, cbar_kws={'label': 'Average Temperature (°C)'})
        ax.set_title("Average Temperature by Year and Month")
        ax.set_ylabel("Year")
        ax.set_xlabel("Month")
        
        st.pyplot(fig)

    st.markdown("---")

    # --- AGRICULTURE RECOMMENDATIONS & ANOMALY DATA ---
    st.header("🌱 Agriculture Planning and Recommendations")
    
    col_insights, col_data = st.columns([2, 1])

    with col_insights:
        insights_list = generate_insights(yearly_rainfall_data, risk_index)
        st.markdown("#### Climate-Based Analysis:")
        for insight in insights_list:
            st.success(f"• {insight}")
    
    with col_data:
        st.markdown("#### Annual Anomaly Data")
        st.dataframe(yearly_rainfall_data[['Year', 'Anomaly']].round(1), width='stretch')

    # --- PRESENTATION CONTACT FOOTER ---
    st.markdown("""
    <div class="contact-footer">
        <h4>Presentation Contact: Hermann, Senior Data Analyst</h4>
        <p>
            This analysis was prepared to demonstrate advanced data visualization and agricultural insight generation.
            <br>For collaboration, consulting, or project inquiries, please reach out:
        </p>
        <p>
            📧 **Email:** <a href="mailto:hermanndataanalytics@gmail.com">hermanndataanalytics@gmail.com</a> 
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main_app()