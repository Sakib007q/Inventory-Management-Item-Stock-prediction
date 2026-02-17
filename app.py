import streamlit as st
import pandas as pd
import pickle

# --- CONFIG ---
st.set_page_config(page_title="Inventory Prediction", layout="wide")

# --- LOAD MODEL ---
@st.cache_resource
def load_artifacts():
    try:
        with open('gb_model_artifacts.pkl', 'rb') as file:
            return pickle.load(file)
    except FileNotFoundError:
        return None

data = load_artifacts()

if not data:
    st.error("Artifacts file not found. Please run the training cell first!")
    st.stop()

model = data["model"]
model_features = data["features"]
metrics = data["metrics"]

# --- SIDEBAR INPUTS ---
st.sidebar.header("📦 Input Parameters")

# Lists cleaned of formatting errors
categories = ['Clothing', 'Electronics', 'Groceries', 'Home & kitchen']

subcategories = [
    'Appliances', 'Audio', 'Beverages', 'Cookware', 'Dairy', 'Decor', 'Footwear', 
    'Fragrances', 'Fresh Produce', 'Frozen', 'Furniture', 'Haircare', 'Kids', 
    'Laptops', 'Makeup', 'Men', 'Personal Care', 'Skincare', 'Smartphones', 
    'Snacks', 'Storage', 'Tablets', 'Women'
]

store_types = ['Hypermarket', 'Supermarket', 'Warehouse']

cities = [
    'Baltimore', 'Boston', 'Chicago', 'Dallas', 'Denver', 'Detroit', 'Houston', 
    'Indianapolis', 'Kansas City', 'Los Angeles', 'Memphis', 'Miami', 'Milwaukee', 
    'Minneapolis', 'Nashville', 'New Orleans', 'New York', 'Oklahoma City', 
    'Philadelphia', 'Phoenix', 'San Francisco', 'Seattle', 'St. Louis', 'Washington DC'
]

seasons = ['Spring', 'Summer', 'Winter', 'Fall'] 

# Widgets
cat = st.sidebar.selectbox("Category", categories)
subcat = st.sidebar.selectbox("Subcategory", subcategories)
store = st.sidebar.selectbox("Store Type", store_types)
city = st.sidebar.selectbox("City", cities)
season = st.sidebar.selectbox("Season", seasons)
stock = st.sidebar.number_input("Current Stock", min_value=0, value=100)
promo = st.sidebar.radio("Promotion?", ["No", "Yes"])

# --- PREDICTION ---
if st.sidebar.button("Predict Stock Needs"):
    
    # 1. Prepare raw input
    raw_input = pd.DataFrame([{
        'current_stock_level': stock,
        'is_promotion': 1 if promo == "Yes" else 0,
        'category': cat,
        'subcategory': subcat,
        'store_type': store,
        'city': city,
        'season': season
    }])

    # 2. One-Hot Encode
    input_ohe = pd.get_dummies(raw_input)

    # 3. Align Columns
    # This aligns the user input with the training features
    input_final = input_ohe.reindex(columns=model_features, fill_value=0)

    # 4. Predict
    prediction = model.predict(input_final)[0]

    # 5. Display
    st.title("Prediction Result")
    c1, c2 = st.columns(2)
    c1.metric("Predicted Units to Stock", value=f"{prediction:.2f}")
    c2.metric("Model R2 Score", metrics.get('R2', 0.85))

    # --- DEBUG SECTION (Helps you see if data is flowing correctly) ---
    with st.expander("See What the Model Sees"):
        st.write("Active Features (Should be 1):")
        # Show only columns that are NOT zero
        st.write(input_final.loc[:, (input_final != 0).any(axis=0)])
    
    # Feature Importance
    st.subheader("Feature Importance")
    try:
        importance = pd.DataFrame({
            'Feature': model_features, 
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False).head(10)
        st.bar_chart(importance.set_index('Feature'))
    except:
        st.info("Feature importance not available for this model type.")
