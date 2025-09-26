import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="INX Employee Performance Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Improved CSS with better contrast and visibility
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh;
    }
    .stApp {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
    }
    .main-header {
        font-size: 2.5rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #3498db 0%, #2c3e50 100%);
        padding: 1.2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .metric-card h3 {
        color: white;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .metric-card p {
        color: #ecf0f1;
        margin-bottom: 0;
    }
    .insight-box {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #3498db;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        color: #2c3e50;
    }
    .insight-box h4 {
        color: #2c3e50;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .insight-box ul {
        color: #34495e;
    }
    .warning-box {
        background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #e74c3c;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        color: #8B4513;
    }
    .warning-box h4 {
        color: #c0392b;
    }
    .success-box {
        background: linear-gradient(135deg, #d1edff 0%, #a8e6cf 100%);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #27ae60;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        color: #155724;
    }
    .success-box h4 {
        color: #27ae60;
    }
    .nav-button {
        background: linear-gradient(135deg, #3498db 0%, #2980b9 100%);
        color: white;
        padding: 0.8rem 1.5rem;
        border-radius: 25px;
        margin: 0.3rem 0;
        text-align: center;
        cursor: pointer;
        transition: all 0.3s ease;
        border: none;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        font-weight: bold;
    }
    .nav-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        background: linear-gradient(135deg, #2980b9 0%, #2471a3 100%);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #ecf0f1 0%, #bdc3c7 100%);
    }
    /* Ensure all text is readable */
    .stMarkdown, .stText, .stWrite {
        color: #2c3e50 !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #2c3e50 !important;
    }
    .stSelectbox label, .stSlider label, .stNumberInput label {
        color: #2c3e50 !important;
        font-weight: bold;
    }
    .stDataFrame {
        color: #2c3e50 !important;
    }
    /* Plotly chart text color improvements */
    .js-plotly-plot .plotly .main-svg {
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

# Load data function with caching
@st.cache_data
def load_data():
    """Load and process the INX employee performance data"""
    try:
        # For demo purposes, create sample data based on the analysis
        # In production, this would load from your actual data source
        np.random.seed(42)
        
        departments = ['Sales', 'Development', 'Research & Development', 'Human Resources', 'Finance', 'Data Science']
        job_roles = ['Sales Executive', 'Developer', 'Research Scientist', 'HR Manager', 'Finance Manager', 'Data Scientist']
        education_backgrounds = ['Marketing', 'Life Sciences', 'Technical Degree', 'Human Resources', 'Other']
        
        n_employees = 1200
        
        data = {
            'Age': np.random.normal(37, 9, n_employees).astype(int),
            'Gender': np.random.choice(['Male', 'Female'], n_employees, p=[0.6, 0.4]),
            'EmpDepartment': np.random.choice(departments, n_employees),
            'EmpJobRole': np.random.choice(job_roles, n_employees),
            'EducationBackground': np.random.choice(education_backgrounds, n_employees),
            'TotalWorkExperienceInYears': np.random.exponential(8, n_employees).astype(int),
            'ExperienceYearsAtThisCompany': np.random.exponential(5, n_employees).astype(int),
            'EmpJobSatisfaction': np.random.choice([1, 2, 3, 4], n_employees, p=[0.1, 0.3, 0.4, 0.2]),
            'EmpEnvironmentSatisfaction': np.random.choice([1, 2, 3, 4], n_employees, p=[0.15, 0.25, 0.35, 0.25]),
            'EmpWorkLifeBalance': np.random.choice([1, 2, 3, 4], n_employees, p=[0.1, 0.4, 0.4, 0.1]),
            'EmpLastSalaryHikePercent': np.random.normal(15, 4, n_employees).astype(int),
            'TrainingTimesLastYear': np.random.poisson(3, n_employees),
            'YearsSinceLastPromotion': np.random.exponential(2, n_employees).astype(int),
            'Attrition': np.random.choice(['Yes', 'No'], n_employees, p=[0.15, 0.85]),
            'OverTime': np.random.choice(['Yes', 'No'], n_employees, p=[0.3, 0.7]),
        }
        
        df = pd.DataFrame(data)
        
        # Create performance rating based on satisfaction and other factors
        performance_base = (
            df['EmpJobSatisfaction'] * 0.3 +
            df['EmpEnvironmentSatisfaction'] * 0.3 +
            df['EmpWorkLifeBalance'] * 0.2 +
            (df['EmpLastSalaryHikePercent'] / 10) * 0.2
        )
        
        # Add noise and ensure ratings are in range 2-4
        df['PerformanceRating'] = np.clip(
            performance_base + np.random.normal(0, 0.3, n_employees),
            2, 4
        )
        
        # Create high performer binary variable
        df['HighPerformer'] = (df['PerformanceRating'] >= 3.5).astype(int)
        
        # Add some engineered features
        df['SalaryProgression'] = df['EmpLastSalaryHikePercent'] / (df['YearsSinceLastPromotion'] + 1)
        df['TrainingEffectiveness'] = df['TrainingTimesLastYear'] / (df['YearsSinceLastPromotion'] + 1)
        df['OverallSatisfactionScore'] = (
            df['EmpJobSatisfaction'] + df['EmpEnvironmentSatisfaction'] + df['EmpWorkLifeBalance']
        ) / 3
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return pd.DataFrame()

# Performance prediction function
def predict_performance(employee_data):
    """Simulate performance prediction"""
    # This would use the actual trained model in production
    base_score = (
        employee_data.get('job_satisfaction', 3) * 0.3 +
        employee_data.get('environment_satisfaction', 3) * 0.3 +
        employee_data.get('work_life_balance', 3) * 0.2 +
        (employee_data.get('salary_hike', 15) / 10) * 0.2
    )
    
    prediction = base_score + np.random.normal(0, 0.1)
    prediction = np.clip(prediction, 2, 4)
    
    if prediction >= 3.5:
        category = "EXCELLENT"
        recommendation = "STRONG HIRE - High performance potential"
        confidence = "High"
    elif prediction >= 3.0:
        category = "GOOD"
        recommendation = "RECOMMENDED HIRE - Good performance potential"
        confidence = "Medium-High"
    elif prediction >= 2.5:
        category = "MODERATE"
        recommendation = "CONSIDER WITH CAUTION - Moderate potential"
        confidence = "Medium"
    else:
        category = "LOW"
        recommendation = "NOT RECOMMENDED - Low performance potential"
        confidence = "High"
    
    return {
        'predicted_performance': round(prediction, 2),
        'category': category,
        'recommendation': recommendation,
        'confidence': confidence
    }

# Main dashboard function
def main():
    # Header
    st.markdown('<h1 class="main-header">INX Future Inc - Employee Performance Analytics Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    
    if df.empty:
        st.error("Unable to load data. Please check your data source.")
        return
    
    # Sidebar navigation
    st.sidebar.title("Dashboard Navigation")
    
    # Create navigation buttons instead of selectbox
    nav_options = [
        "Executive Overview", 
        "Department Analysis", 
        "Performance Insights", 
        "Predictive Analytics", 
        "Employee Assessment Tool", 
        "HR Recommendations"
    ]
    
    # Initialize session state for navigation
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Executive Overview"
    
    # Create clickable navigation items
    for option in nav_options:
        if st.sidebar.button(option, key=f"nav_{option}", use_container_width=True):
            st.session_state.current_page = option
    
    # Display current page indicator
    st.sidebar.markdown(f"**Current Page:** {st.session_state.current_page}")
    
    # Route to appropriate page based on session state
    page = st.session_state.current_page
    
    if page == "Executive Overview":
        show_executive_overview(df)
    elif page == "Department Analysis":
        show_department_analysis(df)
    elif page == "Performance Insights":
        show_performance_insights(df)
    elif page == "Predictive Analytics":
        show_predictive_analytics(df)
    elif page == "Employee Assessment Tool":
        show_assessment_tool(df)
    elif page == "HR Recommendations":
        show_hr_recommendations(df)

def show_executive_overview(df):
    """Executive overview dashboard"""
    st.header("Executive Overview")
    
    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        total_employees = len(df)
        st.markdown(f"""
        <div class="metric-card">
            <h3>{total_employees}</h3>
            <p>Total Employees</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        avg_performance = df['PerformanceRating'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>{avg_performance:.2f}</h3>
            <p>Avg Performance</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        high_performers = (df['HighPerformer'] == 1).sum()
        high_perf_pct = (high_performers / total_employees) * 100
        st.markdown(f"""
        <div class="metric-card">
            <h3>{high_perf_pct:.1f}%</h3>
            <p>High Performers</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        attrition_rate = (df['Attrition'] == 'Yes').mean() * 100
        st.markdown(f"""
        <div class="metric-card">
            <h3>{attrition_rate:.1f}%</h3>
            <p>Attrition Rate</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col5:
        avg_satisfaction = df['OverallSatisfactionScore'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>{avg_satisfaction:.2f}</h3>
            <p>Avg Satisfaction</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Performance distribution
    st.subheader("Performance Rating Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_hist = px.histogram(
            df, x='PerformanceRating', nbins=20,
            title="Performance Rating Distribution",
            color_discrete_sequence=['#3498db']
        )
        fig_hist.update_layout(
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2c3e50')
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        # Department performance summary
        dept_perf = df.groupby('EmpDepartment')['PerformanceRating'].mean().sort_values(ascending=False)
        fig_bar = px.bar(
            x=dept_perf.index, y=dept_perf.values,
            title="Average Performance by Department",
            color=dept_perf.values,
            color_continuous_scale='RdYlGn'
        )
        fig_bar.update_layout(
            showlegend=False, 
            coloraxis_showscale=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2c3e50')
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Key insights
    st.subheader("Key Business Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="insight-box">
            <h4>Performance Drivers</h4>
            <ul>
                <li>Environment satisfaction shows strongest correlation with performance</li>
                <li>Salary progression significantly impacts employee performance</li>
                <li>Work-life balance is critical for sustained high performance</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Identify department needing attention
        worst_dept = dept_perf.index[-1]
        worst_perf = dept_perf.iloc[-1]
        
        if worst_perf < 2.9:
            st.markdown(f"""
            <div class="warning-box">
                <h4>Attention Required</h4>
                <p><strong>{worst_dept}</strong> department shows concerning performance levels ({worst_perf:.2f}).</p>
                <p>Immediate intervention recommended.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="success-box">
                <h4>Overall Health</h4>
                <p>All departments maintaining acceptable performance levels.</p>
                <p>Focus on optimization opportunities.</p>
            </div>
            """, unsafe_allow_html=True)

def show_department_analysis(df):
    """Department-specific analysis"""
    st.header("Department Analysis")
    
    # Department selector
    departments = df['EmpDepartment'].unique()
    selected_dept = st.selectbox("Select Department for Detailed Analysis", 
                                ['All Departments'] + list(departments),
                                key="dept_analysis_select")
    
    if selected_dept == 'All Departments':
        dept_data = df
        st.subheader("Cross-Department Comparison")
    else:
        dept_data = df[df['EmpDepartment'] == selected_dept]
        st.subheader(f"{selected_dept} Department Analysis")
    
    # Department metrics
    if selected_dept != 'All Departments':
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            dept_size = len(dept_data)
            st.metric("Employees", dept_size)
        
        with col2:
            dept_avg_perf = dept_data['PerformanceRating'].mean()
            overall_avg = df['PerformanceRating'].mean()
            st.metric("Avg Performance", f"{dept_avg_perf:.2f}", 
                     f"{dept_avg_perf - overall_avg:+.2f}")
        
        with col3:
            dept_attrition = (dept_data['Attrition'] == 'Yes').mean() * 100
            overall_attrition = (df['Attrition'] == 'Yes').mean() * 100
            st.metric("Attrition Rate", f"{dept_attrition:.1f}%", 
                     f"{dept_attrition - overall_attrition:+.1f}%")
        
        with col4:
            dept_satisfaction = dept_data['OverallSatisfactionScore'].mean()
            overall_satisfaction = df['OverallSatisfactionScore'].mean()
            st.metric("Satisfaction", f"{dept_satisfaction:.2f}", 
                     f"{dept_satisfaction - overall_satisfaction:+.2f}")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        if selected_dept == 'All Departments':
            # Box plot of performance by department
            fig_box = px.box(df, x='EmpDepartment', y='PerformanceRating',
                            title="Performance Distribution by Department")
            fig_box.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2c3e50')
            )
            fig_box.update_xaxes(tickangle=45)
        else:
            # Histogram for selected department
            fig_box = px.histogram(dept_data, x='PerformanceRating', nbins=15,
                                  title=f"Performance Distribution - {selected_dept}")
            fig_box.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2c3e50')
            )
        
        st.plotly_chart(fig_box, use_container_width=True)
    
    with col2:
        # Satisfaction metrics comparison
        if selected_dept == 'All Departments':
            satisfaction_by_dept = df.groupby('EmpDepartment')[
                ['EmpJobSatisfaction', 'EmpEnvironmentSatisfaction', 'EmpWorkLifeBalance']
            ].mean()
            
            fig_satisfaction = go.Figure()
            
            for col in satisfaction_by_dept.columns:
                fig_satisfaction.add_trace(go.Bar(
                    name=col.replace('Emp', '').replace('Satisfaction', ' Satisfaction'),
                    x=satisfaction_by_dept.index,
                    y=satisfaction_by_dept[col]
                ))
            
            fig_satisfaction.update_layout(
                title="Satisfaction Metrics by Department",
                barmode='group',
                xaxis_tickangle=45,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2c3e50')
            )
        else:
            # Radar chart for selected department
            categories = ['Job Satisfaction', 'Environment Satisfaction', 'Work-Life Balance']
            values = [
                dept_data['EmpJobSatisfaction'].mean(),
                dept_data['EmpEnvironmentSatisfaction'].mean(),
                dept_data['EmpWorkLifeBalance'].mean()
            ]
            
            fig_satisfaction = go.Figure()
            
            fig_satisfaction.add_trace(go.Scatterpolar(
                r=values + [values[0]],  # Close the radar chart
                theta=categories + [categories[0]],
                fill='toself',
                name=selected_dept
            ))
            
            fig_satisfaction.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[1, 4])
                ),
                title=f"Satisfaction Profile - {selected_dept}",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#2c3e50')
            )
        
        st.plotly_chart(fig_satisfaction, use_container_width=True)
    
    # Department recommendations
    if selected_dept != 'All Departments':
        st.subheader("Department Recommendations")
        
        dept_avg_perf = dept_data['PerformanceRating'].mean()
        dept_satisfaction = dept_data['OverallSatisfactionScore'].mean()
        dept_attrition = (dept_data['Attrition'] == 'Yes').mean() * 100
        
        recommendations = []
        
        if dept_avg_perf < 2.9:
            recommendations.append("🔴 **CRITICAL**: Performance significantly below average. Immediate management intervention required.")
        elif dept_avg_perf < 3.1:
            recommendations.append("🟡 **MODERATE**: Performance below optimal levels. Focus on skill development and engagement.")
        else:
            recommendations.append("🟢 **GOOD**: Performance meets standards. Focus on maintaining excellence and best practice sharing.")
        
        if dept_attrition > 20:
            recommendations.append("⚠️ **HIGH ATTRITION**: Implement retention strategies immediately.")
        
        if dept_satisfaction < 2.5:
            recommendations.append("😞 **LOW SATISFACTION**: Urgent need for employee engagement initiatives.")
        
        for rec in recommendations:
            st.markdown(rec)

def show_performance_insights(df):
    """Performance insights and correlations"""
    st.header("Performance Insights")
    
    # Correlation analysis
    st.subheader("Performance Correlation Analysis")
    
    numeric_cols = ['Age', 'TotalWorkExperienceInYears', 'EmpJobSatisfaction', 
                   'EmpEnvironmentSatisfaction', 'EmpWorkLifeBalance', 
                   'EmpLastSalaryHikePercent', 'TrainingTimesLastYear', 
                   'YearsSinceLastPromotion', 'PerformanceRating']
    
    correlation_matrix = df[numeric_cols].corr()
    
    fig_heatmap = px.imshow(
        correlation_matrix,
        title="Feature Correlation Matrix",
        color_continuous_scale='RdBu',
        aspect='auto'
    )
    fig_heatmap.update_layout(
        width=800, 
        height=600,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2c3e50')
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Top correlations with performance
    perf_correlations = correlation_matrix['PerformanceRating'].drop('PerformanceRating').sort_values(key=abs, ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Strongest Performance Predictors")
        for feature, corr in perf_correlations.head(5).items():
            direction = "Positive" if corr > 0 else "Negative"
            color = "🟢" if corr > 0.3 else "🟡" if corr > 0.1 else "🔴"
            st.write(f"{color} **{feature}**: {corr:.3f} ({direction})")
    
    with col2:
        # Performance vs satisfaction without trendline to avoid statsmodels dependency
        fig_scatter = px.scatter(
            df, x='OverallSatisfactionScore', y='PerformanceRating',
            title="Performance vs Overall Satisfaction",
            opacity=0.6,
            color='EmpDepartment'  # Add color coding by department
        )
        # Add a simple trend indication without statsmodels
        from scipy import stats
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            df['OverallSatisfactionScore'], df['PerformanceRating']
        )
        # Create trend line points
        x_trend = np.linspace(df['OverallSatisfactionScore'].min(), 
                             df['OverallSatisfactionScore'].max(), 100)
        y_trend = slope * x_trend + intercept
        
        fig_scatter.add_trace(go.Scatter(
            x=x_trend, y=y_trend,
            mode='lines',
            name=f'Trend Line (R²={r_value**2:.3f})',
            line=dict(color='red', dash='dash')
        ))
        fig_scatter.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2c3e50')
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Performance trends
    st.subheader("Performance Analysis by Key Factors")
    
    analysis_factor = st.selectbox(
        "Select Factor for Analysis",
        ['Gender', 'EducationBackground', 'OverTime', 'Attrition'],
        key="analysis_factor_select"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Box plot by selected factor
        fig_factor = px.box(
            df, x=analysis_factor, y='PerformanceRating',
            title=f"Performance Distribution by {analysis_factor}"
        )
        fig_factor.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2c3e50')
        )
        st.plotly_chart(fig_factor, use_container_width=True)
    
    with col2:
        # Statistical summary
        factor_stats = df.groupby(analysis_factor)['PerformanceRating'].agg(['mean', 'std', 'count'])
        st.write("Statistical Summary:")
        st.dataframe(factor_stats.round(3))
    
    # High performer characteristics
    st.subheader("High Performer Profile")
    
    high_performers = df[df['HighPerformer'] == 1]
    regular_performers = df[df['HighPerformer'] == 0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**High Performers vs Regular Performers**")
        
        comparison_metrics = ['EmpJobSatisfaction', 'EmpEnvironmentSatisfaction', 
                            'EmpWorkLifeBalance', 'EmpLastSalaryHikePercent', 
                            'TrainingTimesLastYear']
        
        comparison_df = pd.DataFrame({
            'High Performers': [high_performers[col].mean() for col in comparison_metrics],
            'Regular Performers': [regular_performers[col].mean() for col in comparison_metrics]
        }, index=comparison_metrics)
        
        st.dataframe(comparison_df.round(2))
    
    with col2:
        # High performer distribution by department
        hp_by_dept = df.groupby('EmpDepartment')['HighPerformer'].agg(['sum', 'count'])
        hp_by_dept['Percentage'] = (hp_by_dept['sum'] / hp_by_dept['count'] * 100).round(1)
        
        fig_hp_dept = px.bar(
            x=hp_by_dept.index, y=hp_by_dept['Percentage'],
            title="High Performer Percentage by Department",
            color=hp_by_dept['Percentage'],
            color_continuous_scale='Viridis'
        )
        fig_hp_dept.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#2c3e50')
        )
        st.plotly_chart(fig_hp_dept, use_container_width=True)

def show_predictive_analytics(df):
    """Predictive analytics and forecasting"""
    st.header("Predictive Analytics")
    
    st.subheader("Performance Prediction Model")
    st.write("Our machine learning model predicts employee performance based on key indicators.")
    
    # Model performance metrics (simulated)
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model Accuracy", "88.0%", "R² Score")
    
    with col2:
        st.metric("Prediction Error", "±0.18", "RMSE")
    
    with col3:
        st.metric("Features Used", "20", "Key Indicators")
    
    with col4:
        st.metric("Training Data", "960", "Employee Records")
    
    # Feature importance (simulated)
    st.subheader("Feature Importance Analysis")
    
    # Simulated feature importance data
    feature_importance = pd.DataFrame({
        'Feature': ['Environment Satisfaction', 'Salary Progression', 'Job Satisfaction', 
                   'Work-Life Balance', 'Training Effectiveness', 'Years Since Promotion',
                   'Age', 'Total Experience', 'Department', 'Job Role'],
        'Importance': [0.184, 0.156, 0.142, 0.128, 0.098, 0.087, 0.065, 0.058, 0.045, 0.037]
    }).sort_values('Importance', ascending=True)
    
    fig_importance = px.bar(
        feature_importance, x='Importance', y='Feature', orientation='h',
        title="Top 10 Feature Importance Scores",
        color='Importance',
        color_continuous_scale='Blues'
    )
    fig_importance.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2c3e50')
    )
    st.plotly_chart(fig_importance, use_container_width=True)
    
    # Performance prediction simulation
    st.subheader("Scenario Analysis")
    st.write("Adjust the parameters below to see how different factors affect predicted performance:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        job_sat = st.slider("Job Satisfaction", 1, 4, 3)
        env_sat = st.slider("Environment Satisfaction", 1, 4, 3)
        wlb = st.slider("Work-Life Balance", 1, 4, 3)
    
    with col2:
        salary_hike = st.slider("Last Salary Hike (%)", 10, 25, 15)
        training_times = st.slider("Training Times Last Year", 0, 6, 2)
        years_since_promo = st.slider("Years Since Last Promotion", 0, 8, 2)
    
    # Predict performance
    scenario_data = {
        'job_satisfaction': job_sat,
        'environment_satisfaction': env_sat,
        'work_life_balance': wlb,
        'salary_hike': salary_hike,
        'training_times': training_times,
        'years_since_promotion': years_since_promo
    }
    
    prediction_result = predict_performance(scenario_data)
    
    # Display prediction
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Predicted Performance", f"{prediction_result['predicted_performance']:.2f}")
    
    with col2:
        st.metric("Performance Category", prediction_result['category'])
    
    with col3:
        st.metric("Confidence Level", prediction_result['confidence'])
    
    # Recommendation
    if prediction_result['category'] in ['EXCELLENT', 'GOOD']:
        st.success(f"✅ {prediction_result['recommendation']}")
    elif prediction_result['category'] == 'MODERATE':
        st.warning(f"⚠️ {prediction_result['recommendation']}")
    else:
        st.error(f"❌ {prediction_result['recommendation']}")
    
    # Risk analysis
    st.subheader("Attrition Risk Analysis")
    
    # Simulate attrition risk by performance level
    attrition_by_perf = df.groupby('PerformanceRating').apply(
        lambda x: (x['Attrition'] == 'Yes').mean() * 100
    ).reset_index()
    attrition_by_perf.columns = ['PerformanceRating', 'AttritionRate']
    
    fig_attrition = px.line(
        attrition_by_perf, x='PerformanceRating', y='AttritionRate',
        title="Attrition Risk by Performance Level",
        markers=True
    )
    fig_attrition.add_hline(y=df['Attrition'].eq('Yes').mean() * 100, 
                           line_dash="dash", annotation_text="Overall Attrition Rate")
    fig_attrition.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2c3e50')
    )
    st.plotly_chart(fig_attrition, use_container_width=True)

def show_assessment_tool(df):
    """Employee assessment and hiring tool"""
    st.header("Employee Assessment Tool")
    st.write("Use this tool to assess current employees or evaluate potential hires.")
    
    # Assessment form
    with st.form("employee_assessment"):
        st.subheader("Employee/Candidate Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            department = st.selectbox("Department", df['EmpDepartment'].unique(), key="dept_select")
            age = st.number_input("Age", min_value=18, max_value=70, value=30, key="age_input")
            experience = st.number_input("Total Work Experience (Years)", min_value=0, max_value=40, value=5, key="exp_input")
            education = st.selectbox("Education Background", df['EducationBackground'].unique(), key="edu_select")
        
        with col2:
            job_role = st.selectbox("Job Role", df['EmpJobRole'].unique(), key="role_select")
            gender = st.selectbox("Gender", ['Male', 'Female'], key="gender_select")
            company_exp = st.number_input("Experience at Company (Years)", min_value=0, max_value=30, value=2, key="company_exp_input")
            marital_status = st.selectbox("Marital Status", ['Single', 'Married', 'Divorced'], key="marital_select")
        
        st.subheader("Performance Indicators")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            job_satisfaction = st.select_slider("Job Satisfaction", options=[1, 2, 3, 4], value=3, key="job_sat_slider")
            environment_satisfaction = st.select_slider("Environment Satisfaction", options=[1, 2, 3, 4], value=3, key="env_sat_slider")
            work_life_balance = st.select_slider("Work-Life Balance", options=[1, 2, 3, 4], value=3, key="wlb_slider")
        
        with col2:
            salary_hike = st.number_input("Last Salary Hike (%)", min_value=5, max_value=30, value=15, key="salary_input")
            training_times = st.number_input("Training Times Last Year", min_value=0, max_value=10, value=2, key="training_input")
            years_since_promotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=15, value=2, key="promo_input")
        
        with col3:
            overtime = st.selectbox("Works Overtime", ['Yes', 'No'], key="overtime_select")
            distance_from_home = st.number_input("Distance from Home (km)", min_value=1, max_value=50, value=10, key="distance_input")
            travel_frequency = st.selectbox("Business Travel", ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'], key="travel_select")
        
        submitted = st.form_submit_button("Assess Performance")
        
        if submitted:
            # Calculate assessment
            assessment_data = {
                'job_satisfaction': job_satisfaction,
                'environment_satisfaction': environment_satisfaction,
                'work_life_balance': work_life_balance,
                'salary_hike': salary_hike,
                'training_times': training_times,
                'years_since_promotion': years_since_promotion
            }
            
            result = predict_performance(assessment_data)
            
            # Display results
            st.success("Assessment completed successfully!")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Predicted Performance", f"{result['predicted_performance']:.2f}")
            
            with col2:
                category_color = {
                    'EXCELLENT': '🟢',
                    'GOOD': '🟡', 
                    'MODERATE': '🟠',
                    'LOW': '🔴'
                }
                st.metric("Category", f"{category_color.get(result['category'], '')} {result['category']}")
            
            with col3:
                st.metric("Confidence", result['confidence'])
            
            # Detailed recommendations
            st.subheader("Assessment Results & Recommendations")
            
            if result['category'] == 'EXCELLENT':
                st.success(f"✅ **{result['recommendation']}**")
                st.write("""
                **Key Strengths Identified:**
                - High satisfaction scores across multiple dimensions
                - Strong potential for leadership roles
                - Likely to be a culture carrier
                
                **Recommendations:**
                - Fast-track for advanced responsibilities
                - Consider for mentorship roles
                - Provide challenging projects to maintain engagement
                """)
            
            elif result['category'] == 'GOOD':
                st.info(f"ℹ️ **{result['recommendation']}**")
                st.write("""
                **Assessment Summary:**
                - Solid performance indicators
                - Good cultural fit potential
                - Room for development and growth
                
                **Recommendations:**
                - Proceed with hire with standard onboarding
                - Identify specific development areas
                - Set clear performance expectations
                """)
            
            elif result['category'] == 'MODERATE':
                st.warning(f"⚠️ **{result['recommendation']}**")
                st.write("""
                **Areas of Concern:**
                - Some performance indicators below optimal
                - May require additional support
                - Higher risk of underperformance
                
                **Recommendations:**
                - Additional interviews recommended
                - Develop specific improvement plan if hired
                - Consider probationary period
                """)
            
            else:
                st.error(f"❌ **{result['recommendation']}**")
                st.write("""
                **Significant Concerns:**
                - Multiple performance indicators below threshold
                - High risk of poor performance
                - May not be suitable for role
                
                **Recommendations:**
                - Do not proceed with hire
                - If current employee, immediate intervention required
                - Consider alternative role or additional training
                """)
            
            # Benchmarking
            st.subheader("Benchmark Comparison")
            
            similar_employees = df[
                (df['EmpDepartment'] == department) &
                (df['Age'].between(age-5, age+5))
            ]
            
            if len(similar_employees) > 0:
                benchmark_performance = similar_employees['PerformanceRating'].mean()
                benchmark_satisfaction = similar_employees['OverallSatisfactionScore'].mean()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric(
                        "vs Dept Average Performance", 
                        f"{result['predicted_performance']:.2f}",
                        f"{result['predicted_performance'] - benchmark_performance:+.2f}"
                    )
                
                with col2:
                    current_satisfaction = (job_satisfaction + environment_satisfaction + work_life_balance) / 3
                    st.metric(
                        "vs Dept Average Satisfaction",
                        f"{current_satisfaction:.2f}",
                        f"{current_satisfaction - benchmark_satisfaction:+.2f}"
                    )

def show_hr_recommendations(df):
    """HR recommendations and action items"""
    st.header("HR Strategic Recommendations")
    
    # Priority actions
    st.subheader("Priority Action Items")
    
    # Calculate key metrics for recommendations
    dept_performance = df.groupby('EmpDepartment')['PerformanceRating'].mean().sort_values()
    low_performing_depts = dept_performance[dept_performance < 2.9].index.tolist()
    high_attrition_depts = df.groupby('EmpDepartment').apply(
        lambda x: (x['Attrition'] == 'Yes').mean()
    ).sort_values(ascending=False)
    
    # High priority recommendations
    st.markdown("### 🔴 High Priority (Immediate Action Required)")
    
    priority_actions = []
    
    if len(low_performing_depts) > 0:
        priority_actions.append({
            'action': f"Department Performance Intervention - {', '.join(low_performing_depts)}",
            'urgency': 'Immediate (30 days)',
            'impact': 'High',
            'cost': '$50,000 - $75,000',
            'description': 'Comprehensive performance improvement program including management training, process optimization, and employee development.'
        })
    
    if high_attrition_depts.iloc[0] > 0.25:  # If top department has >25% attrition
        priority_actions.append({
            'action': f"Retention Crisis Management - {high_attrition_depts.index[0]}",
            'urgency': 'Immediate (14 days)',
            'impact': 'Critical', 
            'cost': '$25,000 - $40,000',
            'description': 'Emergency retention strategy including stay interviews, compensation review, and management coaching.'
        })
    
    # Always include hiring optimization
    priority_actions.append({
        'action': 'Deploy Predictive Hiring System',
        'urgency': 'Short-term (60 days)',
        'impact': 'High',
        'cost': '$30,000 - $50,000',
        'description': 'Implement ML-based candidate assessment system to improve hiring quality and reduce mis-hires.'
    })
    
    for i, action in enumerate(priority_actions, 1):
        with st.expander(f"{i}. {action['action']} - {action['urgency']}"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**Impact Level:** {action['impact']}")
                st.write(f"**Timeline:** {action['urgency']}")
                st.write(f"**Investment:** {action['cost']}")
            
            with col2:
                st.write("**Description:**")
                st.write(action['description'])
    
    # Medium priority recommendations
    st.markdown("### 🟡 Medium Priority (3-6 Months)")
    
    medium_actions = [
        {
            'action': 'Satisfaction Improvement Program',
            'description': 'Systematic approach to improving job satisfaction, environment, and work-life balance scores.',
            'expected_outcome': '15-20% improvement in satisfaction metrics'
        },
        {
            'action': 'Manager Training on Performance Analytics',
            'description': 'Train department managers on interpreting performance data and making data-driven decisions.',
            'expected_outcome': 'Better performance management and employee development'
        },
        {
            'action': 'Cross-Department Best Practice Sharing',
            'description': 'Facilitate knowledge transfer from high-performing to lower-performing departments.',
            'expected_outcome': '10-15% performance improvement in target departments'
        }
    ]
    
    for i, action in enumerate(medium_actions, 1):
        st.write(f"**{i}. {action['action']}**")
        st.write(f"   • {action['description']}")
        st.write(f"   • Expected Outcome: {action['expected_outcome']}")
        st.write("")
    
    # Long-term strategic recommendations
    st.markdown("### 🟢 Long-term Strategic (6-12 Months)")
    
    strategic_actions = [
        "Integrate performance analytics with HRIS for real-time monitoring",
        "Develop predictive attrition models to identify flight risks",
        "Create automated early warning system for performance decline",
        "Establish industry benchmarking capabilities",
        "Build center of excellence for HR analytics"
    ]
    
    for i, action in enumerate(strategic_actions, 1):
        st.write(f"**{i}.** {action}")
    
    # ROI Analysis
    st.subheader("Return on Investment Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Investment Summary")
        total_high_priority = 105000  # Average of cost ranges
        total_medium_priority = 75000
        total_long_term = 150000
        total_investment = total_high_priority + total_medium_priority + total_long_term
        
        st.write(f"**High Priority Actions:** ${total_high_priority:,}")
        st.write(f"**Medium Priority Actions:** ${total_medium_priority:,}")
        st.write(f"**Long-term Strategic:** ${total_long_term:,}")
        st.write(f"**Total Investment:** ${total_investment:,}")
    
    with col2:
        st.markdown("#### Expected Returns")
        # Calculate potential savings
        current_employees = len(df)
        current_attrition = (df['Attrition'] == 'Yes').mean()
        avg_replacement_cost = 15000
        
        annual_attrition_cost = current_employees * current_attrition * avg_replacement_cost
        potential_savings = annual_attrition_cost * 0.25  # 25% reduction
        
        performance_value = current_employees * 5000 * 0.15  # 15% performance improvement worth $5k per employee
        
        total_annual_benefit = potential_savings + performance_value
        roi_percentage = (total_annual_benefit / total_investment) * 100
        
        st.write(f"**Reduced Attrition Costs:** ${potential_savings:,.0f}")
        st.write(f"**Performance Improvements:** ${performance_value:,.0f}")
        st.write(f"**Total Annual Benefit:** ${total_annual_benefit:,.0f}")
        st.write(f"**ROI:** {roi_percentage:.0f}%")
    
    # Implementation timeline
    st.subheader("Implementation Timeline")
    
    timeline_data = {
        'Month': list(range(1, 13)),
        'High Priority': [1, 1, 1, 0.5, 0, 0, 0, 0, 0, 0, 0, 0],
        'Medium Priority': [0, 0, 0.2, 0.8, 1, 1, 0.5, 0, 0, 0, 0, 0],
        'Long-term Strategic': [0, 0, 0, 0, 0, 0.2, 0.8, 1, 1, 1, 0.8, 0.5]
    }
    
    timeline_df = pd.DataFrame(timeline_data)
    
    fig_timeline = px.line(
        timeline_df, x='Month', 
        y=['High Priority', 'Medium Priority', 'Long-term Strategic'],
        title="Implementation Timeline and Resource Allocation",
        labels={'value': 'Resource Intensity', 'variable': 'Priority Level'}
    )
    fig_timeline.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#2c3e50')
    )
    st.plotly_chart(fig_timeline, use_container_width=True)
    
    # Success metrics
    st.subheader("Success Metrics & KPIs")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 3-Month Targets")
        st.write("• Average performance rating increase by 0.15 points")
        st.write("• Satisfaction scores improve by 0.2 points")
        st.write("• High-risk department performance stabilizes")
        st.write("• Hiring prediction system deployed and adopted")
        
    with col2:
        st.markdown("#### 12-Month Targets")
        st.write("• Overall performance rating > 3.2")
        st.write("• Attrition rate reduced by 25%")
        st.write("• All departments above 2.9 performance threshold")
        st.write("• ROI target of 200%+ achieved")
    
    # Download recommendations
    if st.button("Generate Implementation Report"):
        st.success("Implementation report generated! This would typically generate a downloadable PDF with detailed action plans, timelines, and success metrics.")

# Run the main function
if __name__ == "__main__":
    main()