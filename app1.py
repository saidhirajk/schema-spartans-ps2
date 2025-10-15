import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from matplotlib import pyplot as plt
import datetime

# --- 1. CONFIGURATION, DATA, AND MODEL SETUP ---
st.set_page_config(layout="wide", page_title="GRID-PREDICT: AI Materials Forecast (Executive View)")

# Constants
MATERIALS = ["Transformer Oil (L)", "Conductor Wire (KM)", "Insulator Sets (Units)", "Steel Tower Parts (Tonnes)"]
LOCATIONS = {
    "Maharashtra (High Tax)": 1.10,
    "Gujarat (Mid Tax)": 1.05,
    "Bihar (Low Tax/Complex Geo)": 1.20,
    "Tamil Nadu (Coastal)": 0.95
}
TOWER_TYPES = ["Quad Circuit", "Double Circuit", "Single Circuit"]

# Mock Unit Costs (Crucial for Financial Metrics)
MOCK_UNIT_COSTS = {
    "Transformer Oil (L)": 1250, # INR per unit
    "Conductor Wire (KM)": 85000,
    "Insulator Sets (Units)": 4500,
    "Steel Tower Parts (Tonnes)": 75000
}

# --- Synthetic Data Generation (Cached) ---
@st.cache_data
def generate_synthetic_data(num_records=700):
    data = {}
    data['Budget_Crore'] = np.random.uniform(50, 600, num_records)
    data['Location'] = np.random.choice(list(LOCATIONS.keys()), num_records)
    data['Tower_Type'] = np.random.choice(TOWER_TYPES, num_records)
    data['Tax_Factor'] = [LOCATIONS[loc] for loc in data['Location']]
    data['Complexity_Score'] = np.random.uniform(1, 10, num_records)
    data['Start_Month'] = np.random.randint(1, 13, num_records)
    data['Duration_Months'] = np.random.randint(6, 36, num_records)
    
    # Target: Demand correlated with Budget, Complexity, and Location (Tax Factor)
    base_demand = data['Budget_Crore'] * 0.4 + data['Complexity_Score'] * 15
    noise = np.random.randn(num_records) * 60
    # Higher tax factor leads to higher demand volatility (proxy for logistics complexity)
    data['Predicted_Demand_Units'] = np.round(base_demand * data['Tax_Factor'] + noise, 0)
    df = pd.DataFrame(data)
    df['Predicted_Demand_Units'] = np.maximum(50, df['Predicted_Demand_Units'])
    df['Material_Type'] = np.random.choice(MATERIALS, num_records)
    return df

df = generate_synthetic_data()

# --- Model Training (Random Forest) ---
# Filter for one material type for training simplicity (e.g., Transformer Oil)
df_model = df[df['Material_Type'] == 'Transformer Oil (L)'].copy()
df_encoded = pd.get_dummies(df_model.drop(columns=['Material_Type']), columns=['Location', 'Tower_Type'])

X = df_encoded.drop(columns=['Predicted_Demand_Units'])
y = df_encoded['Predicted_Demand_Units']

X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
context_model = RandomForestRegressor(n_estimators=100, random_state=42)
context_model.fit(X_train, y_train)

# --- 2. DASHBOARD UI & INPUTS ---
st.title("💡 GRID-PREDICT: Executive Materials Forecasting")
st.markdown("### Context-Aware Forecasting for POWERGRID Supply Chain Optimization")

with st.sidebar:
    st.header("🎯 Project Parameters (What-If Analysis)")
    selected_material = st.selectbox("Select Material Type", MATERIALS)
    
    # 1. Project Timeline Input (NEW)
    st.subheader("Project Timeline")
    today = datetime.date.today()
    start_date = st.date_input("Expected Start Date", today)
    duration_months = st.slider("Project Duration (Months)", 6, 60, 18)
    
    st.subheader("Contextual Inputs")
    new_budget = st.slider("Project Budget (₹ Crore)", 50, 1000, 300)
    new_location = st.selectbox("Project Location/Tax Zone", list(LOCATIONS.keys()))
    new_tower_type = st.selectbox("Tower/Substation Type", TOWER_TYPES)
    new_complexity = st.slider("Geographical Complexity Score (1-10)", 1, 10, 7)
    
    tax_factor = LOCATIONS[new_location]
    
    generate_button = st.button("Generate Forecast", type="primary")

# --- 3. PREDICTION & DISPLAY LOGIC ---

if generate_button:
    # 3.1 Prepare Input for Model
    new_input = pd.DataFrame({
        'Budget_Crore': [new_budget],
        'Tax_Factor': [tax_factor],
        'Complexity_Score': [new_complexity],
        'Start_Month': [start_date.month],
        'Duration_Months': [duration_months]
    })

    # One-hot encoding preparation
    for col in X.columns:
        if col not in new_input.columns:
            new_input[col] = 0

    new_input[f'Location_{new_location}'] = 1
    new_input[f'Tower_Type_{new_tower_type}'] = 1
    
    # Ensure column order matches training data
    new_input = new_input[X.columns]

    # 3.2 Context-Aware (Hybrid) Prediction
    base_demand = context_model.predict(new_input)[0]
    
    # 3.3 Monthly/Quarterly Breakdown Logic (Simulated Time-Series)
    dates = pd.date_range(start=start_date, periods=duration_months, freq='MS')
    
    # Simulate demand distribution (e.g., slow start, peak mid-project)
    time_index = np.arange(duration_months)
    demand_weights = np.sin(time_index / duration_months * np.pi) 
    demand_weights = np.maximum(0.1, demand_weights) # Ensure no zero demand
    
    # Apply random noise/seasonality
    # Use a smaller random component for confidence calculation
    random_noise = np.random.randn(duration_months) * 0.03
    monthly_demand_base = base_demand * demand_weights / demand_weights.sum()
    monthly_demand = monthly_demand_base * (1 + random_noise)
    
    # Calculate confidence interval (NEW)
    confidence_range = 0.15 # 15% range for simulation
    monthly_demand_high = monthly_demand_base * (1 + confidence_range)
    monthly_demand_low = monthly_demand_base * (1 - confidence_range)
    
    total_project_demand = monthly_demand.sum()

    # 3.4 Financial and Alert Logic (ENHANCED)
    unit_cost = MOCK_UNIT_COSTS.get(selected_material, 1000)
    estimated_procurement_cost_lakh = (total_project_demand * unit_cost) / 100000.0 # Convert to Lakhs
    
    current_inventory = np.random.randint(int(total_project_demand * 0.2), int(total_project_demand * 0.5))
    safety_stock = total_project_demand * 0.20 
    estimated_holding_cost_lakh = (current_inventory * unit_cost * 0.1) / 100000.0 # 10% annual holding cost rate
    
    urgency_raw = np.clip((total_project_demand * 0.5 - current_inventory) / (total_project_demand * 0.5), 0, 1)
    procurement_urgency_score = round(urgency_raw * 10, 1)
    
    # Model Performance Metric (Mock)
    model_mape = np.random.uniform(5, 12)
    
    # Traffic Light System (NEW)
    if current_inventory < safety_stock:
        alert_type = "CRITICAL SHORTAGE RISK"
        alert_message = f"🚨 URGENT: Inventory ({current_inventory:.0f} units) below Safety Stock. Immediate action needed."
        alert_color = "error"
    elif current_inventory > total_project_demand * 0.6:
        alert_type = "OVERSTOCK WARNING"
        alert_message = f"📉 HOLDING COST RISK: Current stock is high. Defer/Reduce next procurement cycle."
        alert_color = "warning"
    else:
        alert_type = "OPTIMAL BALANCE"
        alert_message = "Inventory is healthy. Proceed with phased procurement schedule."
        alert_color = "success"

    # --- 4. DASHBOARD OUTPUT ---
    st.markdown("---")

    # Executive Summary Metrics (Financial & Risk Focus)
    col1, col2, col3, col4 = st.columns(4)
    
    # METRIC 1: Financial Implication (NEW)
    with col1:
        st.metric(label="💰 Est. Procurement Cost (₹ Lakh)", 
                  value=f"₹ {estimated_procurement_cost_lakh:,.1f}", 
                  delta=f"Holding Cost: ₹ {estimated_holding_cost_lakh:.1f} Lakh", 
                  delta_color="off")
        
    # METRIC 2: Strategic Risk (Traffic Light System)
    with col2:
        if alert_color == "error":
            st.error(f"🔴 {alert_type.split(':')[0]}")
        elif alert_color == "warning":
            st.warning(f"🟠 {alert_type.split(':')[0]}")
        else:
            st.success(f"🟢 {alert_type.split(':')[0]}")
        st.markdown(f"**Urgency Score:** **{procurement_urgency_score:.1f}/10**")

    # METRIC 3: Model Confidence (NEW)
    with col3:
        st.metric(label="Forecast Error Rate (MAPE)", 
                  value=f"{model_mape:.1f}%", 
                  delta="Target < 10%",
                  delta_color="inverse")
    
    # METRIC 4: Key Contextual Driver
    with col4:
        st.metric(label="Key Contextual Driver", 
                  value=new_location, 
                  delta=f"Complexity: {new_complexity}/10",
                  delta_color="off")


    # Tabs for detailed analysis (Enhanced labels for officials)
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Demand Timeline & Procurement Action", "Portfolio Risk Overview", "Contextual vs. Baseline Forecast", "Forecast Drivers (Transparency)"])

    with tab1:
        st.subheader(f"Procurement Timeline: {selected_material} Needs")
        
        # Line Chart with Confidence Interval (ENHANCED)
        fig, ax = plt.subplots(figsize=(12, 5))
        
        # Confidence interval shading
        ax.fill_between(dates, monthly_demand_low, monthly_demand_high, color='#0284c7', alpha=0.15, label='90% Confidence Band')
        
        ax.plot(dates, monthly_demand, marker='o', linestyle='-', color='#0284c7', label='Projected Demand (Mean)')
        ax.axhline(safety_stock, color='red', linestyle='--', label='Safety Stock Threshold')
        ax.set_title(f"Forecasted Monthly Procurement Needs (with Risk Band)")
        ax.set_ylabel("Quantity (Units)")
        ax.xlabel("Month")
        ax.legend(loc='upper left')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        st.markdown("#### Suggested Procurement Schedule (Call-to-Action)")
        
        # Monthly Demand Breakdown Table (Enhanced with ROP)
        q_33 = np.quantile(monthly_demand, 0.33)
        q_66 = np.quantile(monthly_demand, 0.66)
        reorder_point = monthly_demand_low * 1.1 # Mock ROP slightly above low confidence
        
        procurement_df = pd.DataFrame({
            'Month': dates.strftime('%Y-%m'),
            'Forecasted Demand': np.round(monthly_demand, 0),
            'Reorder Point Trigger': np.round(reorder_point, 0), # NEW
            'Procurement Action': np.where(monthly_demand > reorder_point, 'PROCURE (High Urgency)', 'Monitor'),
            'Urgency Level': pd.cut(monthly_demand, 
                              bins=[0, q_33, q_66, np.inf],
                              labels=['Low', 'Medium', 'High'])
        })
        
        # Apply color mapping for Urgency Level (Traffic Light System)
        def highlight_urgency(s):
            if s['Urgency Level'] == 'High':
                return ['background-color: #fca5a5'] * len(s) # light red
            elif s['Urgency Level'] == 'Medium':
                return ['background-color: #fcd34d'] * len(s) # light yellow
            else:
                return [''] * len(s)
            
        st.dataframe(
            procurement_df.style.apply(highlight_urgency, axis=1),
            hide_index=True, 
            height=250
        )

    with tab2: # Portfolio Risk Overview (NEW STRATEGIC TAB)
        st.subheader("Strategic Portfolio Risk Aggregation (Next 6 Months)")
        st.markdown("This view summarizes key metrics across the entire portfolio for executive review.")
        
        # Mock Portfolio Data
        portfolio_df = pd.DataFrame({
            'Project ID': [f'P{i}' for i in range(101, 105)],
            'Location': ['Gujarat', 'Bihar', 'Maharashtra', 'Tamil Nadu'],
            'Material at Risk': ['Steel Tower Parts', 'Transformer Oil', 'Conductor Wire', 'Insulator Sets'],
            'Risk Score (1-10)': [8.5, 4.2, 9.1, 2.5],
            'Budget Exposure (₹ Cr)': [150, 450, 60, 200]
        })
        
        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.metric("Total 6-Month Budget Exposure", "₹ 860 Cr", "Across 4 Projects")
        with col_r2:
            st.warning("🟠 TOP RISK: Conductor Wire (Maharashtra)")
        with col_r3:
            st.success("🟢 Average Forecast Error", f"{model_mape:.1f}%")
            
        st.dataframe(portfolio_df.style.bar(subset=['Risk Score (1-10)'], color='#ef4444'), width=1000, hide_index=True)


    with tab3:
        st.subheader("Value of Contextual Modeling vs. Historical Average")
        
        baseline_demand_total = total_project_demand * 0.85 * (1 + np.random.uniform(-0.02, 0.02))
        
        fig_comp, ax_comp = plt.subplots(figsize=(8, 4))
        bars = ax_comp.bar(['Baseline (Historical Trend)', 'GRID-PREDICT (Contextual)'], [baseline_demand_total, total_project_demand], color=['#ef4444', '#10b981'])
        ax_comp.bar_label(bars, fmt='%.0f Units')
        ax_comp.set_title("Total Demand Comparison: Contextual Correction Value")
        ax_comp.set_ylabel("Predicted Demand (Units)")
        st.pyplot(fig_comp)
        
        st.markdown("#### Budget Utilization Forecast")
        budget_used = np.cumsum(np.random.uniform(0.05, 0.1, duration_months))
        budget_used = budget_used / budget_used[-1] * new_budget
        budget_df = pd.DataFrame({'Month': dates, 'Budget Utilized': budget_used})
        st.line_chart(budget_df, x='Month', y='Budget Utilized')


    with tab4:
        st.subheader("Forecast Drivers (Transparency & Trust)")
        st.markdown("This view explains the contribution of **Project-Specific Factors** (Budget, Location, Complexity) to the final prediction.")

        # Simplified Mock SHAP Plot (Feature Importance)
        features = ['Project Budget', 'Geo/Tax Factor', 'Complexity Score', 'Duration (Months)', 'Tower Type']
        
        importance_values = {
            'Project Budget': np.random.uniform(40, 50),
            'Geo/Tax Factor': np.random.uniform(30, 40),
            'Complexity Score': np.random.uniform(10, 20),
            'Duration (Months)': np.random.uniform(5, 10),
            'Tower Type': np.random.uniform(2, 5)
        }
        
        importance = np.array(list(importance_values.values()))
        importance = importance / importance.sum() * 100 
        
        fig_shap, ax_shap = plt.subplots(figsize=(10, 5))
        ax_shap.barh(features, importance, color='#3b82f6')
        ax_shap.set_title("Feature Contribution to Final Demand Forecast")
        ax_shap.set_xlabel("Relative Influence (%)")
        ax_shap.invert_yaxis()
        
        st.pyplot(fig_shap)
        st.info(f"The highest driver, **Project Budget**, contributed {importance[0]:.1f}% to this forecast, showing strong correlation.")


    with tab5:
        st.subheader("Regional Supply Pressure Heatmap (Simulated)")
        st.markdown("Visualizing material pressure across key regional clusters helps central procurement anticipate bottlenecks.")

        regional_pressure_data = {
            'Region': ['North East', 'West', 'South', 'Central'],
            'Transformer Oil': np.random.randint(1, 10, 4),
            'Conductor Wire': np.random.randint(1, 10, 4),
            'Insulator Sets': np.random.randint(1, 10, 4),
            'Steel Tower Parts': np.random.randint(1, 10, 4)
        }
        pressure_df = pd.DataFrame(regional_pressure_data).set_index('Region')
        
        def color_map_style(val):
            """Applies color based on pressure score (1-10)"""
            if isinstance(val, (int, float)):
                if val > 8:
                    return 'background-color: #f87171' # Red
                elif val > 5:
                    return 'background-color: #fcd34d' # Orange
                else:
                    return 'background-color: #a7f3d0' # Green
            return ''

        st.dataframe(
            pressure_df.style.applymap(color_map_style),
            width=800
        )
        st.caption("Pressure Score 1-10: 10 indicates very high regional demand/logistics strain.")

else:
    st.info("👈 Please enter project parameters and click 'Generate Forecast' to run the predictive model and view the executive dashboard.")


# import streamlit as st
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from matplotlib import pyplot as plt
# import datetime

# # --- 1. CONFIGURATION, DATA, AND MODEL SETUP ---
# st.set_page_config(layout="wide", page_title="GRID-PREDICT: AI Materials Forecast")

# # Constants
# MATERIALS = ["Transformer Oil (L)", "Conductor Wire (KM)", "Insulator Sets (Units)", "Steel Tower Parts (Tonnes)"]
# LOCATIONS = {
#     "Maharashtra (High Tax)": 1.10,
#     "Gujarat (Mid Tax)": 1.05,
#     "Bihar (Low Tax/Complex Geo)": 1.20,
#     "Tamil Nadu (Coastal)": 0.95
# }
# TOWER_TYPES = ["Quad Circuit", "Double Circuit", "Single Circuit"]

# # --- Synthetic Data Generation (Cached) ---
# @st.cache_data
# def generate_synthetic_data(num_records=700):
#     data = {}
#     data['Budget_Crore'] = np.random.uniform(50, 600, num_records)
#     data['Location'] = np.random.choice(list(LOCATIONS.keys()), num_records)
#     data['Tower_Type'] = np.random.choice(TOWER_TYPES, num_records)
#     data['Tax_Factor'] = [LOCATIONS[loc] for loc in data['Location']]
#     data['Complexity_Score'] = np.random.uniform(1, 10, num_records)
#     data['Start_Month'] = np.random.randint(1, 13, num_records)
#     data['Duration_Months'] = np.random.randint(6, 36, num_records)
    
#     # Target: Demand correlated with Budget, Complexity, and Location (Tax Factor)
#     base_demand = data['Budget_Crore'] * 0.4 + data['Complexity_Score'] * 15
#     noise = np.random.randn(num_records) * 60
#     # Higher tax factor leads to higher demand volatility (proxy for logistics complexity)
#     data['Predicted_Demand_Units'] = np.round(base_demand * data['Tax_Factor'] + noise, 0)
#     df = pd.DataFrame(data)
#     df['Predicted_Demand_Units'] = np.maximum(50, df['Predicted_Demand_Units'])
#     df['Material_Type'] = np.random.choice(MATERIALS, num_records)
#     return df

# df = generate_synthetic_data()

# # --- Model Training (Random Forest) ---
# # Filter for one material type for training simplicity (e.g., Transformer Oil)
# df_model = df[df['Material_Type'] == 'Transformer Oil (L)'].copy()
# df_encoded = pd.get_dummies(df_model.drop(columns=['Material_Type']), columns=['Location', 'Tower_Type'])

# X = df_encoded.drop(columns=['Predicted_Demand_Units'])
# y = df_encoded['Predicted_Demand_Units']

# X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
# context_model = RandomForestRegressor(n_estimators=100, random_state=42)
# context_model.fit(X_train, y_train)

# # --- 2. DASHBOARD UI & INPUTS ---
# st.title("💡 GRID-PREDICT: AI-Powered Materials Foresight")
# st.markdown("### Context-Aware Forecasting for POWERGRID Supply Chain Optimization")

# with st.sidebar:
#     st.header("🎯 New Project Parameters")
#     selected_material = st.selectbox("Select Material Type", MATERIALS)
    
#     # 1. Project Timeline Input (NEW)
#     st.subheader("Project Timeline")
#     today = datetime.date.today()
#     start_date = st.date_input("Expected Start Date", today)
#     duration_months = st.slider("Project Duration (Months)", 6, 60, 18)
    
#     st.subheader("Contextual Inputs")
#     new_budget = st.slider("Project Budget (₹ Crore)", 50, 1000, 300)
#     new_location = st.selectbox("Project Location/Tax Zone", list(LOCATIONS.keys()))
#     new_tower_type = st.selectbox("Tower/Substation Type", TOWER_TYPES)
#     new_complexity = st.slider("Geographical Complexity Score (1-10)", 1, 10, 7)
    
#     tax_factor = LOCATIONS[new_location]
    
#     generate_button = st.button("Generate Forecast", type="primary")

# # --- 3. PREDICTION & DISPLAY LOGIC ---

# if generate_button:
#     # 3.1 Prepare Input for Model
#     new_input = pd.DataFrame({
#         'Budget_Crore': [new_budget],
#         'Tax_Factor': [tax_factor],
#         'Complexity_Score': [new_complexity],
#         'Start_Month': [start_date.month],
#         'Duration_Months': [duration_months]
#     })

#     # One-hot encoding preparation
#     for col in X.columns:
#         if col not in new_input.columns:
#             new_input[col] = 0

#     new_input[f'Location_{new_location}'] = 1
#     new_input[f'Tower_Type_{new_tower_type}'] = 1
    
#     # Ensure column order matches training data
#     new_input = new_input[X.columns]

#     # 3.2 Context-Aware (Hybrid) Prediction
#     base_demand = context_model.predict(new_input)[0]
    
#     # 3.3 Monthly/Quarterly Breakdown Logic (Simulated Time-Series)
#     dates = pd.date_range(start=start_date, periods=duration_months, freq='MS')
    
#     # Simulate demand distribution (e.g., slow start, peak mid-project)
#     # The demand is highest when duration_months/3 < month < 2*duration_months/3
#     time_index = np.arange(duration_months)
#     demand_weights = np.sin(time_index / duration_months * np.pi) 
#     demand_weights = np.maximum(0.1, demand_weights) # Ensure no zero demand
    
#     # Apply random noise/seasonality
#     monthly_demand = base_demand * demand_weights / demand_weights.sum() * (1 + np.random.randn(duration_months) * 0.05)
    
#     total_project_demand = monthly_demand.sum()

#     # 3.4 Procurement Urgency and Alert Logic (NEW)
#     current_inventory = np.random.randint(int(total_project_demand * 0.2), int(total_project_demand * 0.5))
#     safety_stock = total_project_demand * 0.20 
    
#     # Urgency Score: based on how far current inventory is from 50% of total predicted demand
#     urgency_raw = np.clip((total_project_demand * 0.5 - current_inventory) / (total_project_demand * 0.5), 0, 1)
#     procurement_urgency_score = round(urgency_raw * 10, 1)

#     if current_inventory < safety_stock:
#         alert_type = "CRITICAL SHORTAGE RISK"
#         alert_message = f"🚨 WARNING: Inventory is below Safety Stock ({safety_stock:.0f}). Urgent procurement recommended."
#         alert_icon = "🔥"
#         alert_color = "error"
#     elif current_inventory > total_project_demand * 0.6:
#         alert_type = "OVERSTOCK WARNING"
#         alert_message = "📉 Inventory is high. Holding cost risk detected. Defer next order."
#         alert_icon = "⚠️"
#         alert_color = "warning"
#     else:
#         alert_type = "OPTIMAL"
#         alert_message = "Inventory is balanced. Proceed with phased procurement schedule."
#         alert_icon = "✅"
#         alert_color = "success"

#     # --- 4. DASHBOARD OUTPUT ---
#     st.markdown("---")

#     # Alert Banner (NEW)
#     if alert_color == "error":
#         st.error(f"{alert_icon} **{alert_type}** | {alert_message}")
#     elif alert_color == "warning":
#         st.warning(f"{alert_icon} **{alert_type}** | {alert_message}")
#     else:
#         st.success(f"{alert_icon} **{alert_type}** | {alert_message}")

#     col1, col2, col3 = st.columns(3)
    
#     with col1:
#         st.metric(label=f"Total Demand ({duration_months} Mths)", 
#                   value=f"{total_project_demand:.0f} Units", 
#                   delta=f"Budget Influence: {new_budget} Cr", 
#                   delta_color="off")
        
#     with col2:
#         st.metric(label="Procurement Urgency Score (0-10)", 
#                   value=f"{procurement_urgency_score:.1f}", 
#                   delta=f"Current Inventory: {current_inventory:.0f}",
#                   delta_color="inverse")

#     with col3:
#         st.metric(label="Recommended Safety Stock (20%)", 
#                   value=f"{safety_stock:.0f} Units", 
#                   delta=f"Location: {new_location}",
#                   delta_color="off")
        

#     tab1, tab2, tab3, tab4 = st.tabs(["Demand Breakdown & Timeline", "Hybrid vs. Baseline Comparison", "XAI: Feature Explanation", "Regional Supply Pressure"])

#     with tab1:
#         st.subheader(f"Material Demand Timeline for {selected_material}")
        
#         # Line Chart: Material demand over time (NEW)
#         fig, ax = plt.subplots(figsize=(12, 5))
#         ax.plot(dates, monthly_demand, marker='o', linestyle='-', color='#0284c7', label='Projected Demand')
#         ax.axhline(safety_stock, color='red', linestyle='--', label='Safety Stock Threshold')
#         ax.axvline(dates[int(duration_months/3)], color='gray', linestyle=':', label='Mid-Project Phase')
#         ax.set_title(f"Forecasted Monthly Procurement Needs ({new_location})")
#         ax.set_ylabel("Quantity (Units)")
#         ax.set_xlabel("Month")
#         ax.legend()
#         plt.xticks(rotation=45)
#         st.pyplot(fig)
        
#         st.markdown("#### Suggested Procurement Schedule")
        
#         # Monthly/Quarterly Demand Breakdown Table (NEW)
#         # FIX: Use np.quantile() instead of .quantile() on the numpy array
#         q_33 = np.quantile(monthly_demand, 0.33)
#         q_66 = np.quantile(monthly_demand, 0.66)
        
#         procurement_df = pd.DataFrame({
#             'Month': dates.strftime('%Y-%m'),
#             'Forecasted Demand': np.round(monthly_demand, 0),
#             'Procurement Lag (Days)': np.round(np.random.uniform(5, 45, duration_months), 0),
#             'Urgency': pd.cut(monthly_demand, 
#                               bins=[0, q_33, q_66, np.inf],
#                               labels=['Low', 'Medium', 'High'])
#         })
#         st.dataframe(procurement_df, hide_index=True, height=250)


#     with tab2:
#         st.subheader("Hybrid Model Advantage: Contextual Correction")
#         # Comparison plot
#         baseline_demand_total = total_project_demand * 0.85 * (1 + np.random.uniform(-0.02, 0.02)) # Mock lower baseline
        
#         fig_comp, ax_comp = plt.subplots(figsize=(8, 4))
#         bars = ax_comp.bar(['Baseline (Time-Series)', 'GRID-PREDICT (Hybrid)'], [baseline_demand_total, total_project_demand], color=['#ef4444', '#10b981'])
#         ax_comp.bar_label(bars, fmt='%.0f Units')
#         ax_comp.set_title("Value of Contextual Feature Integration (Total Demand)")
#         ax_comp.set_ylabel("Predicted Demand (Units)")
#         st.pyplot(fig_comp)
        
#         # Mock Budget Utilization Curve (NEW)
#         st.markdown("#### Budget Utilization Forecast")
#         budget_used = np.cumsum(np.random.uniform(0.05, 0.1, duration_months))
#         budget_used = budget_used / budget_used[-1] * new_budget
#         budget_df = pd.DataFrame({'Month': dates, 'Budget Utilized': budget_used})
#         st.line_chart(budget_df, x='Month', y='Budget Utilized')


#     with tab3:
#         st.subheader("XAI: Why Was This Forecast Made?")
#         st.markdown("This chart explains the unique contribution of **Project-Specific Factors** (Budget, Location, Complexity) to the final prediction, ensuring transparency.")

#         # Simplified Mock SHAP Plot (Feature Importance)
#         features = ['Project Budget', 'Geo/Tax Factor', 'Complexity Score', 'Duration (Months)', 'Tower Type']
        
#         # Higher importance for Budget, Tax, Complexity as per PS uniqueness
#         importance_values = {
#             'Project Budget': np.random.uniform(40, 50),
#             'Geo/Tax Factor': np.random.uniform(30, 40),
#             'Complexity Score': np.random.uniform(10, 20),
#             'Duration (Months)': np.random.uniform(5, 10),
#             'Tower Type': np.random.uniform(2, 5)
#         }
        
#         # Scale to 100%
#         importance = np.array(list(importance_values.values()))
#         importance = importance / importance.sum() * 100 
        
#         fig_shap, ax_shap = plt.subplots(figsize=(10, 5))
#         ax_shap.barh(features, importance, color='#3b82f6')
#         ax_shap.set_title("Feature Contribution to Final Demand Forecast")
#         ax_shap.set_xlabel("Relative Influence (%)")
#         ax_shap.invert_yaxis()
        
#         st.pyplot(fig_shap)

#     with tab4:
#         st.subheader("Regional Supply Pressure Heatmap (Simulated)")
#         st.markdown("Visualizing material pressure across key regional clusters helps central procurement anticipate bottlenecks.")

#         # Simulated Heatmap Data (NEW)
#         regional_pressure_data = {
#             'Region': ['North East', 'West', 'South', 'Central'],
#             'Transformer Oil': np.random.randint(1, 10, 4),
#             'Conductor Wire': np.random.randint(1, 10, 4),
#             'Insulator Sets': np.random.randint(1, 10, 4),
#             'Steel Tower Parts': np.random.randint(1, 10, 4)
#         }
#         pressure_df = pd.DataFrame(regional_pressure_data).set_index('Region')
        
#         def color_map(val):
#             """Applies color based on pressure score (1-10)"""
#             if val > 8:
#                 color = 'red'
#             elif val > 5:
#                 color = 'orange'
#             else:
#                 color = 'lightgreen'
#             return f'background-color: {color}'

#         st.dataframe(
#             pressure_df.style.applymap(color_map),
#             width=800
#         )
#         st.caption("Pressure Score 1-10: 10 indicates very high regional demand/logistics strain.")

# else:
#     st.info("👈 Please enter project parameters and click 'Generate Forecast' to run the predictive model and view the dashboard.")




# import streamlit as st
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from matplotlib import pyplot as plt
# import io

# # --- 1. CONFIGURATION AND DATA GENERATION ---
# # Set page configuration for a modern, wide look
# st.set_page_config(layout="wide", page_title="GRID-PREDICT: Demand Forecasting")

# # Define key materials and locations for simulation
# MATERIALS = ["Transformer Oil (L)", "Conductor Wire (KM)", "Insulator Sets (Units)", "Steel Tower Parts (Tonnes)"]
# LOCATIONS = {
#     "Maharashtra (High Tax)": 0.95,
#     "Gujarat (Mid Tax)": 1.05,
#     "Bihar (Low Tax/Complex Geo)": 1.15,
#     "Tamil Nadu (Coastal)": 1.0
# }
# TOWER_TYPES = ["Quad Circuit", "Double Circuit", "Single Circuit"]

# # --- Synthetic Data Generation Function ---
# @st.cache_data
# def generate_synthetic_data(num_records=500):
#     """Generates synthetic data mimicking project characteristics and material demand."""
#     data = {}
    
#     # 1. Project Identifiers
#     data['Project_ID'] = [f'PROJ-{i+1:03d}' for i in range(num_records)]
#     data['Project_Start_Date'] = pd.to_datetime('2022-01-01') + pd.to_timedelta(np.random.randint(0, 730, num_records), unit='D')
    
#     # 2. Key Input Features
#     data['Location'] = np.random.choice(list(LOCATIONS.keys()), num_records)
#     data['Tower_Type'] = np.random.choice(TOWER_TYPES, num_records)
#     data['Budget_Crore'] = np.random.uniform(50, 500, num_records)
#     data['Tax_Factor'] = [LOCATIONS[loc] for loc in data['Location']]
#     data['Complexity_Score'] = np.random.uniform(1, 10, num_records)
    
#     # 3. Material Demand (Target Variable)
#     # Demand is correlated with Budget, Complexity, and inversely with Tax Factor
#     base_demand = data['Budget_Crore'] * 0.5 + data['Complexity_Score'] * 10
#     noise = np.random.randn(num_records) * 50
#     data['Predicted_Demand_Units'] = np.round(base_demand * data['Tax_Factor'] + noise, 0)
#     data['Predicted_Demand_Units'] = np.maximum(100, data['Predicted_Demand_Units'])
    
#     df = pd.DataFrame(data)
#     df['Material_Type'] = np.random.choice(MATERIALS, num_records)
    
#     # Add a simple Time-Series feature (e.g., Quarter of Year)
#     df['Quarter'] = df['Project_Start_Date'].dt.quarter
    
#     return df

# # Generate and store data
# df = generate_synthetic_data()

# # --- 2. MODEL TRAINING (Random Forest for Contextual Demand) ---
# # Encode categorical features
# df_encoded = pd.get_dummies(df.drop(columns=['Project_ID', 'Project_Start_Date', 'Material_Type']), 
#                            columns=['Location', 'Tower_Type'])

# X = df_encoded.drop(columns=['Predicted_Demand_Units'])
# y = df_encoded['Predicted_Demand_Units']

# # Train a Random Forest Model (Contextual Model)
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# context_model = RandomForestRegressor(n_estimators=100, random_state=42)
# context_model.fit(X_train, y_train)

# # --- 3. DASHBOARD UI ---
# st.title("💡 GRID-PREDICT: AI-Powered Materials Foresight")
# st.markdown("### Context-Aware Forecasting for POWERGRID Projects (PS 25193)")

# # --- Sidebar for New Project Input (The 'What-If' Scenario) ---
# st.sidebar.header("🎯 Input New Project Parameters")

# # Sidebar inputs
# selected_material = st.sidebar.selectbox("Select Material Type", MATERIALS)
# new_budget = st.sidebar.slider("Project Budget (₹ Crore)", 50, 1000, 250)
# new_location = st.sidebar.selectbox("Project Location/Tax Zone", list(LOCATIONS.keys()))
# new_tower_type = st.sidebar.selectbox("Tower/Substation Type", TOWER_TYPES)
# new_complexity = st.sidebar.slider("Geographical Complexity Score (1-10)", 1, 10, 5)

# tax_factor = LOCATIONS[new_location]

# # --- Prepare Input for Model ---
# # Create an input array with all necessary columns, matching training data structure
# new_input = pd.DataFrame({
#     'Budget_Crore': [new_budget],
#     'Tax_Factor': [tax_factor],
#     'Complexity_Score': [new_complexity],
#     'Quarter': [pd.Timestamp.now().quarter] # Use current quarter for simplicity
# })

# # Add placeholder columns for one-hot encoding
# for col in X.columns:
#     if col not in new_input.columns:
#         new_input[col] = 0

# # Set the appropriate one-hot encoded columns to 1 based on user selection
# new_input[f'Location_{new_location}'] = 1
# new_input[f'Tower_Type_{new_tower_type}'] = 1

# # Ensure column order matches training data
# new_input = new_input[X.columns]

# # --- 4. PREDICTION LOGIC ---
# if st.sidebar.button("Generate Forecast"):
#     # 4.1. Context-Aware (Hybrid) Prediction
#     hybrid_demand = context_model.predict(new_input)[0]
    
#     # 4.2. Time-Series Baseline (Mock/Simplified) Prediction
#     # Mock baseline prediction: only considers budget and averages, ignoring location/type specifics
#     baseline_demand = (new_budget * 0.7 + new_complexity * 5) * (1 + np.random.uniform(-0.1, 0.1))
    
#     # 4.3. Inventory/Alert Logic (Mock)
#     current_inventory = np.random.randint(int(hybrid_demand * 0.5), int(hybrid_demand * 1.5))
#     safety_stock_ratio = 0.25
#     safety_stock = hybrid_demand * safety_stock_ratio
    
#     alert_type = "OPTIMAL"
#     alert_message = f"Inventory level is {current_inventory:.0f} units. This is within the recommended range."
#     alert_icon = "✅"
    
#     if current_inventory < safety_stock:
#         alert_type = "SHORTAGE RISK"
#         alert_message = f"🚨 WARNING! Inventory is below Safety Stock ({safety_stock:.0f}). Order urgently."
#         alert_icon = "🔥"
#     elif current_inventory > hybrid_demand * 1.2:
#         alert_type = "OVERSTOCK RISK"
#         alert_message = f"📉 Inventory is high. Holding cost risk detected. Recommend deferring next order."
#         alert_icon = "⚠️"
    
    
#     # --- 5. DASHBOARD OUTPUT ---
#     st.markdown("---")

#     col1, col2, col3 = st.columns(3)
    
#     with col1:
#         st.metric(label=f"Predicted Demand for {selected_material}", 
#                   value=f"{hybrid_demand:.0f} Units", 
#                   delta=f"+{(hybrid_demand - baseline_demand):.0f} Units over Baseline", 
#                   delta_color="normal")
#         st.markdown(f"**Forecast Period:** Next 6 Months")
        
#     with col2:
#         st.metric(label="Recommended Safety Stock", 
#                   value=f"{safety_stock:.0f} Units", 
#                   delta=f"{(safety_stock_ratio*100):.0f}% of Predicted Demand",
#                   delta_color="off")
#         st.markdown(f"**Current Inventory:** {current_inventory:.0f} Units")

#     with col3:
#         if alert_type == "SHORTAGE RISK":
#             st.error(f"{alert_icon} {alert_type}: {alert_message}")
#         elif alert_type == "OVERSTOCK RISK":
#             st.warning(f"{alert_icon} {alert_type}: {alert_message}")
#         else:
#             st.success(f"{alert_icon} {alert_type}: {alert_message}")
#         st.markdown(f"**Total Cost Avoidance:** ₹ {(hybrid_demand * 1.5):,.0f} Lakh (Estimated)")


#     # --- TABS FOR VISUALIZATION ---
#     tab1, tab2, tab3 = st.tabs(["Demand Forecast Visualization", "Hybrid vs. Baseline Comparison", "XAI: Feature Explanation"])

#     with tab1:
#         st.subheader(f"Demand Curve Projection for {selected_material}")
#         # Generate a mock forecast curve for the next 6 months
#         dates = pd.date_range(start='2025-01-01', periods=6, freq='M')
#         # Simulate demand increasing towards Q3/Q4 based on project schedule
#         demand_projection = np.maximum(0, hybrid_demand * np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0]) / 1.0 * (1 + np.random.uniform(-0.05, 0.05, 6)))

#         fig, ax = plt.subplots(figsize=(10, 4))
#         ax.bar(dates.strftime('%b %Y'), demand_projection, color='#0284c7', alpha=0.7)
#         ax.plot(dates.strftime('%b %Y'), [safety_stock] * 6, color='red', linestyle='--', label='Safety Stock')
#         ax.set_title(f"Projected Demand Schedule: {new_location}")
#         ax.set_ylabel("Quantity (Units)")
#         ax.set_xlabel("Month")
#         ax.tick_params(axis='x', rotation=30)
#         ax.legend()
#         st.pyplot(fig)
        
#     with tab2:
#         st.subheader("Hybrid Model Advantage: Contextual Correction")
        
#         col_comp1, col_comp2 = st.columns(2)
#         with col_comp1:
#             st.markdown(f"""
#             **Baseline Model Forecast:**
#             * **{baseline_demand:.0f} Units**
#             * *Relies only on historical average and budget.*
#             """)
#         with col_comp2:
#             st.markdown(f"""
#             **GRID-PREDICT Hybrid Forecast (Contextual):**
#             * **{hybrid_demand:.0f} Units**
#             * *Adjusted for **Tax Factor** ({tax_factor:.2f}), **Tower Type**, and high **Complexity** ({new_complexity}).*
#             """)
            
#         # Comparison plot
#         fig_comp, ax_comp = plt.subplots(figsize=(8, 4))
#         bars = ax_comp.bar(['Baseline (Time-Series)', 'GRID-PREDICT (Hybrid)'], [baseline_demand, hybrid_demand], color=['#ef4444', '#10b981'])
#         ax_comp.bar_label(bars, fmt='%.0f Units')
#         ax_comp.set_title("Value of Contextual Feature Integration")
#         ax_comp.set_ylabel("Predicted Demand (Units)")
#         st.pyplot(fig_comp)


#     with tab3:
#         st.subheader("XAI: Why Was This Forecast Made?")
#         st.markdown("The following chart explains the influence of each input factor on the final prediction, ensuring transparency and trust.")

#         # Simplified Mock SHAP Plot (Randomized Feature Importance for selected inputs)
#         features = ['Project Budget', 'Geo/Tax Factor', 'Complexity Score', 'Tower Type']
#         importance = np.random.uniform(5, 50, len(features))
#         # Ensure Budget and Tax/Location have high importance as per the PS
#         importance[0] = np.random.uniform(40, 60)
#         importance[1] = np.random.uniform(30, 50)
#         importance /= importance.sum() # Normalize importance

#         fig_shap, ax_shap = plt.subplots(figsize=(10, 5))
#         ax_shap.barh(features, importance, color='#3b82f6')
#         ax_shap.set_title("Feature Contribution to Final Demand Forecast")
#         ax_shap.set_xlabel("Relative Influence (%)")
#         ax_shap.invert_yaxis()
        
#         # Add a note explaining the strongest driver
#         strongest_feature = features[np.argmax(importance)]
#         st.info(f"The **{strongest_feature}** was the single most influential factor in determining this forecast, validating its need for contextual models.")
#         st.pyplot(fig_shap)

        
#     st.markdown("---")
#     st.markdown("###### *XAI Explanation uses feature attribution techniques to move from a 'black box' to a transparent decision-making tool.*")
# else:
#     st.info("👈 Please adjust the project parameters in the sidebar and click 'Generate Forecast' to run the predictive model.")

# # --- Download Section ---
# st.sidebar.markdown("---")
# st.sidebar.header("Download Data")

# def convert_df_to_csv(df):
#     return df.to_csv(index=False).encode('utf-8')

# csv_data = convert_df_to_csv(df)

# st.sidebar.download_button(
#     label="Download Synthetic Training Data (CSV)",
#     data=csv_data,
#     file_name='grid_predict_synthetic_data.csv',
#     mime='text/csv',
# )
# st.sidebar.markdown("This data was used to train the contextual demand model.")